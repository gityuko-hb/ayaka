"""Experts that stream straight into one slab per layer are the ones a second copy would give."""

from __future__ import annotations

import json
import os
import re
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.core.errors import ModelLoadError  # noqa: E402
from ayaka.layers.ffn.moe import MoEBlock  # noqa: E402
from ayaka.memory.expert_pool import PagedExpertPool  # noqa: E402
from ayaka.model_loader import loader, packer  # noqa: E402
from ayaka.model_loader.loader import describe_model, load_model  # noqa: E402
from ayaka.model_loader.packer import load_model_from_aypk, pack_checkpoint  # noqa: E402
from ayaka.model_loader.placed import ExpertSlabs  # noqa: E402
from ayaka.model_loader.source import resolve_source  # noqa: E402
from ayaka.models.registry import resolve_model  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.weights.aypk import (  # noqa: E402
    AypkFile,
    compute_source_fingerprint,
    write_aypk,
)
from ayaka.weights.quant import read_quant_format  # noqa: E402
from fp8_support import fp8_data  # noqa: E402
from gpt2_support import tensor_data  # noqa: E402
from placement_support import tiny_config, write_random_checkpoint  # noqa: E402
from safetensors_files import write_safetensors  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterable

#: Architecture, and whether its checkpoint stacks the experts of a layer in one tensor.
LAYOUTS = (("qwen3_moe", False), ("deepseek", False), ("hybrid_moe", False), ("hybrid_moe", True))


def _pageable(rows: int, slab_bytes: int) -> Any:
    return torch.empty((rows, slab_bytes), dtype=torch.uint8)


def _blocks(model: Any) -> list[MoEBlock]:
    return [module for module in model.modules() if isinstance(module, MoEBlock)]


def _fp8_pool(blocks: list[MoEBlock], device: str, dtype: Any) -> PagedExpertPool:
    experts = blocks[0].experts
    return PagedExpertPool(
        4, len(blocks), experts.num_experts, 128, 128, dtype=dtype, device=device, fp8=True
    )


def _write_fp8(directory: Path, *, stacked: bool = False) -> ModelSourceConfig:
    """Block FP8 with the scales in a shard before the weights, experts stacked on request."""
    from ayaka.configs.model import ModelConfig

    raw: dict[str, Any] = tiny_config(
        "hybrid_moe",
        hidden_size=128,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
    )
    gates = [f"model.language_model.layers.{layer}.mlp.gate" for layer in range(8)]
    raw["quantization_config"] = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": ["lm_head", *gates],
    }
    config = ModelConfig.from_hf_config(raw)
    model: Any = resolve_model(config.architecture)(
        config,
        ops=load_backend(["torch"], device="cpu", dtype=DType.FP32),
        dtype=DType.FP32,
        device="meta",
        quant=read_quant_format(raw),
    )
    model._stacked_experts = stacked
    generator = torch.Generator().manual_seed(5)
    shards: tuple[dict[str, Any], dict[str, Any]] = ({}, {})
    for spec in model.checkpoint_specs():
        value = torch.randn(spec.shape, generator=generator)
        is_scale = spec.name.endswith("_scale")
        name = re.sub(r"weight_scale$", "weight_scale_inv", spec.name)
        if spec.dtype is DType.FP8_E4M3:
            entry = fp8_data(value.to(torch.float8_e4m3fn))
        else:
            entry = tensor_data(value.abs() * 0.03 + 1e-3 if is_scale else value * 0.2)
        shards[0 if is_scale else 1][name] = entry
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    weight_map: dict[str, str] = {}
    for position, entries in enumerate(shards, start=1):
        filename = f"model-{position:05d}-of-00002.safetensors"
        write_safetensors(directory / filename, entries)
        weight_map |= dict.fromkeys(entries, filename)
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    return ModelSourceConfig(str(directory), offline=True)


def _materialize_others(model: Any, store: Any) -> None:
    """Memory for every parameter whose rows do not go to ``store``."""
    for prefix, module in cast("Iterable[tuple[str, Any]]", model.named_modules()):
        for local, parameter in list(module.named_parameters(recurse=False)):
            if not store.holds(f"{prefix}.{local}"):
                memory = torch.empty_like(parameter, device="cpu")
                module.register_parameter(local, torch.nn.Parameter(memory, requires_grad=False))


def _fill_slabs(source: ModelSourceConfig) -> Any:
    """The model with its experts in slabs, whatever the machine would have decided."""
    device = DeviceConfig()
    _, model = describe_model(source, device)
    bound, manifest = loader._bind(model, resolve_source(source))
    slabs = ExpertSlabs(model, allocate=_pageable)
    store = model.weight_store
    assert store is not None
    _materialize_others(model, store)
    model.tie_weights()
    loader._stream(model, bound, manifest=manifest)
    slabs.install()
    return model


def _assert_same_experts(actual: Any, expected: Any) -> None:
    pairs = list(zip(_blocks(actual), _blocks(expected), strict=True))
    assert pairs
    for ours, reference in pairs:
        assert ours.experts.host_slab is not None
        for left, right in zip(ours.experts.stacked(), reference.experts.stacked(), strict=True):
            assert torch.equal(left, right)


@pytest.mark.unit
@pytest.mark.parametrize(("name", "stacked"), LAYOUTS)
def test_unquantized_experts_equal_the_resident_ones(
    tmp_path: Path, name: str, stacked: bool
) -> None:
    directory = write_random_checkpoint(tmp_path, name, stacked=stacked, dtype=torch.bfloat16)
    source = ModelSourceConfig(str(directory), offline=True)
    model = _fill_slabs(source)
    _assert_same_experts(model, load_model(source, DeviceConfig()))
    assert model.weight_store is None


@pytest.mark.unit
@pytest.mark.parametrize("stacked", [False, True])
def test_fp8_experts_and_scales_equal_a_second_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stacked: bool
) -> None:
    """What the loader leaves in the slab is what the pool would have packed after the load."""
    source, device = _write_fp8(tmp_path, stacked=stacked), DeviceConfig()
    separate = load_model(source, device, offload_experts_to_cpu=True)
    monkeypatch.setattr(loader, "should_pin_host_experts", lambda *_: True)
    model = load_model(source, device, offload_experts_to_cpu=True)
    assert model.weight_store is None
    pool = _fp8_pool(_blocks(model), "cpu", torch.float32)
    for ours, reference in zip(_blocks(model), _blocks(separate), strict=True):
        slab, views, scales = pool.pack_host_slab(
            *reference.experts.stacked(), scales=reference.expert_scales()
        )
        assert scales is not None
        assert ours.experts.host_slab is not None
        packed_scales = ours.expert_scales()
        assert packed_scales is not None
        assert ours.experts.host_slab.shape == slab.shape
        assert ours.experts.gate_up_proj.dtype == torch.float8_e4m3fn
        assert ours.experts.gate_up_proj.numel() == 0
        for left, right in zip(
            (*ours.experts.stacked(), *packed_scales), (*views, *scales), strict=True
        ):
            assert torch.equal(left, right)


@pytest.mark.unit
def test_a_pack_written_from_slabs_is_the_one_written_from_matrices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``pack_cache="auto"`` packs after the load, when the experts are only in their slabs."""
    source = _write_fp8(tmp_path / "ckpt")
    files: list[Path] = []
    for pinned in (False, True):
        cache = tmp_path / f"cache-{pinned}"
        monkeypatch.setenv("AYAKA_CACHE_DIR", str(cache))
        monkeypatch.setattr(loader, "should_pin_host_experts", lambda *_, pin=pinned: pin)
        packing = ModelSourceConfig(source.model, offline=True, pack_cache="auto")
        loaded = load_model(packing, DeviceConfig(), offload_experts_to_cpu=True)
        handle = getattr(loaded, "_aypk_build_handle", None)
        if handle is not None:
            handle.wait()
        files += (cache / "packed").glob("*.ayaka")
    with AypkFile(files[0]) as matrices, AypkFile(files[1]) as slabs:
        assert set(slabs.tensors) == set(matrices.tensors)
        for name, entry in matrices.tensors.items():
            other = slabs.tensors[name]
            assert (other.shape, other.dtype, other.layout) == (
                entry.shape,
                entry.dtype,
                entry.layout,
            )
            assert other.crc32 == entry.crc32, name


@pytest.mark.unit
def test_slabs_of_another_size_are_refused(tmp_path: Path) -> None:
    source = ModelSourceConfig(str(write_random_checkpoint(tmp_path, "hybrid_moe")), offline=True)
    _, model = describe_model(source, DeviceConfig())
    slabs = ExpertSlabs(model, allocate=lambda rows, size: _pageable(rows, size + 16))
    with pytest.raises(ModelLoadError, match="MoE layer 0"):
        slabs.install()


@pytest.mark.gpu
def test_the_pool_takes_the_slab_as_it_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No second copy: the pool never packs, and pages the very memory the loader filled."""
    source = _write_fp8(tmp_path)
    device = DeviceConfig(device="cuda", dtype=DType.BF16, backends=("torch",))
    model = load_model(source, device, offload_experts_to_cpu=True, expert_pin_mode="all")

    def packs(*_: object, **__: object) -> None:
        raise AssertionError("the experts were packed a second time")

    monkeypatch.setattr(PagedExpertPool, "pack_host_slab", packs)
    blocks = _blocks(model)
    pool = _fp8_pool(blocks, "cuda", torch.bfloat16)
    for layer, block in enumerate(blocks):
        slab = block.experts.host_slab
        assert slab is not None
        assert slab.is_pinned()
        block.attach_paged_pool(pool, layer_id=layer)
        assert block.experts.host_slab is slab


@pytest.mark.unit
def test_weight_store_concurrent_write_rows(tmp_path: Path) -> None:
    """Concurrent writes match on both the same-dtype memmove path and dtype conversion path."""
    from concurrent.futures import ThreadPoolExecutor

    directory = write_random_checkpoint(tmp_path, "hybrid_moe", stacked=False, dtype=torch.bfloat16)
    source = ModelSourceConfig(str(directory), offline=True)
    _, model = describe_model(source, DeviceConfig(dtype=DType.FP32))
    slabs = ExpertSlabs(model, allocate=_pageable)
    store = model.weight_store
    assert store is not None
    param_name = sorted(
        n for n, _ in model.named_parameters() if store.holds(n) and n.endswith(".gate_up_proj")
    )[0]
    param_meta = dict(model.named_parameters())[param_name]
    rows, cols = int(param_meta.shape[0]), int(param_meta.shape[1])
    torch.manual_seed(7)
    fp32_data = torch.randn(rows, cols, dtype=torch.float32)
    fp16_data = fp32_data.to(torch.float16)
    chunks = [(r, min(r + 8, rows)) for r in range(0, rows, 8)]

    def write_all(data: Any) -> None:
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(
                ex.map(
                    lambda span: store.write_rows(param_name, span[0], data[span[0] : span[1]]),
                    chunks,
                )
            )

    write_all(fp32_data)
    slabs.install()
    block = _blocks(model)[0]
    got_fast = block.experts.stacked()[0].reshape(rows, cols).clone()
    assert torch.equal(got_fast, fp32_data)

    # Re-create to exercise dtype-converting fallback path (FP16 -> FP32).
    _, model2 = describe_model(source, DeviceConfig(dtype=DType.FP32))
    slabs2 = ExpertSlabs(model2, allocate=_pageable)
    store2 = model2.weight_store
    assert store2 is not None

    def write_fp16(span: tuple[int, int]) -> None:
        store2.write_rows(param_name, span[0], fp16_data[span[0] : span[1]])

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(write_fp16, chunks))
    slabs2.install()
    got_conv = _blocks(model2)[0].experts.stacked()[0].reshape(rows, cols)
    assert torch.equal(got_conv, fp16_data.to(torch.float32))


def _packed_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: Any, *, expert_slab: bool = True
) -> tuple[ModelSourceConfig, Path]:
    """An FP8 checkpoint with its packed file, on a machine that page-locks the experts."""
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    source = _write_fp8(tmp_path / "ckpt")
    path = pack_checkpoint(
        source.model, compute_dtype=DType.FP32, fsync=False, expert_slab=expert_slab
    ).output_path
    monkeypatch.setattr(loader, "should_pin_host_experts", lambda *_: True)
    return ModelSourceConfig(source.model, offline=True, pack_cache=mode), path


def _flip(path: Path, offset: int) -> None:
    with path.open("r+b") as handle:
        handle.seek(offset)
        byte = handle.read(1)[0]
        handle.seek(offset)
        handle.write(bytes([byte ^ 0xFF]))


@pytest.mark.unit
def test_page_locked_experts_come_out_of_a_pack_into_their_slabs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mapped experts would switch the native path of the pool off, so a pack fills slabs too."""
    source, _ = _packed_source(tmp_path, monkeypatch, "require")
    packed = load_model(source, DeviceConfig(), offload_experts_to_cpu=True)
    direct = load_model(
        ModelSourceConfig(source.model, offline=True), DeviceConfig(), offload_experts_to_cpu=True
    )
    _assert_same_experts(packed, direct)
    for ours, reference in zip(_blocks(packed), _blocks(direct), strict=True):
        assert ours.experts.host_slab is not None
        assert reference.experts.host_slab is not None
        assert ours.experts.host_slab.shape == reference.experts.host_slab.shape
        ours_scales = ours.expert_scales()
        ref_scales = reference.expert_scales()
        assert ours_scales is not None
        assert ref_scales is not None
        for left, right in zip(ours_scales, ref_scales, strict=True):
            assert torch.equal(left, right)
    others = dict(direct.named_parameters())
    for name, parameter in packed.named_parameters():
        assert torch.equal(parameter, others[name]), name
    assert packed.weight_store is None


@pytest.mark.unit
@pytest.mark.parametrize("name", ["down_proj", "gate_up_scale"])
def test_a_flipped_byte_in_an_expert_is_never_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    source, path = _packed_source(tmp_path, monkeypatch, "require", expert_slab=False)
    with AypkFile(path) as packed:
        entry = packed.tensors[f"layers.0.mlp.experts.{name}"]
    _flip(path, entry.offset + entry.nbytes // 2)
    with pytest.raises(ModelLoadError, match=f"{name} do not match their checksum"):
        load_model(source, DeviceConfig(), offload_experts_to_cpu=True)


@pytest.mark.unit
def test_a_flipped_byte_in_any_other_copied_tensor_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, path = _packed_source(tmp_path, monkeypatch, "require")
    with AypkFile(path) as packed:
        entry = packed.tensors["layers.1.mlp.gate.weight"]
    _flip(path, entry.offset)
    _, model = describe_model(source, DeviceConfig())
    ExpertSlabs(model, allocate=_pageable)
    store = model.weight_store
    assert store is not None
    _materialize_others(model, store)
    with pytest.raises(ModelLoadError, match=r"gate\.weight do not match"):
        load_model_from_aypk(model, path)


@pytest.mark.unit
def test_a_refused_pack_gives_its_slabs_back_before_the_checkpoint_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two sets of slabs at a time would not fit: one alone may take most of the RAM."""
    source, path = _packed_source(tmp_path, monkeypatch, "auto")
    with AypkFile(path) as packed:
        entry = max(
            (item for item in packed.tensors.values() if item.name.endswith(".__slab__")),
            key=lambda item: item.offset,
        )
    _flip(path, entry.offset + entry.nbytes - 1)
    alive: list[weakref.ref[Any]] = []
    most = 0

    def allocate(rows: int, slab_bytes: int) -> Any:
        nonlocal most
        slab = _pageable(rows, slab_bytes)
        alive.append(weakref.ref(slab))
        most = max(most, sum(ref() is not None for ref in alive))
        return slab

    monkeypatch.setattr(loader, "ExpertSlabs", lambda model: ExpertSlabs(model, allocate=allocate))
    model = load_model(source, DeviceConfig(), offload_experts_to_cpu=True)
    layers = len(_blocks(model))
    assert len(alive) == 2 * layers
    assert most == layers
    reference = load_model(
        ModelSourceConfig(source.model, offline=True), DeviceConfig(), offload_experts_to_cpu=True
    )
    _assert_same_experts(model, reference)


@pytest.mark.unit
def test_a_pack_without_the_scales_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, path = _packed_source(tmp_path, monkeypatch, "require", expert_slab=False)
    with AypkFile(path) as packed:
        entries = [
            (e.name, e.dtype, e.shape, e.layout, bytes(packed.read(e.name)))
            for e in packed.tensors.values()
            if not e.name.endswith("gate_up_scale")
        ]
        key = packed.source_sha256
    write_aypk(path, entries, source_sha256=key, fsync=False)
    with pytest.raises(ModelLoadError, match="gate_up_scale"):
        load_model(source, DeviceConfig(), offload_experts_to_cpu=True)


@pytest.mark.unit
def test_a_changed_header_changes_the_key_of_the_pack(tmp_path: Path) -> None:
    """Even when the size and the time of the shard are what they were."""
    source = _write_fp8(tmp_path)
    shard = next(iter(sorted(tmp_path.glob("*.safetensors"))))
    before, status = compute_source_fingerprint(tmp_path, compute_dtype="bf16"), shard.stat()
    raw = bytearray(shard.read_bytes())
    at = raw.index(b"F32")
    raw[at : at + 3] = b"I32"
    shard.write_bytes(raw)
    os.utime(shard, ns=(status.st_atime_ns, status.st_mtime_ns))
    assert shard.stat().st_size == status.st_size
    assert compute_source_fingerprint(Path(source.model), compute_dtype="bf16") != before


@pytest.mark.unit
def test_non_resident_placement_skips_pack_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-resident placement must not load from AYPK01 and then re-stream via PlacedWeights."""
    from placement_support import place

    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    directory = write_random_checkpoint(tmp_path / "ckpt", "hybrid_moe", dtype=torch.bfloat16)
    pack_checkpoint(directory, compute_dtype=DType.FP32, fsync=False)
    source = ModelSourceConfig(str(directory), offline=True, pack_cache="auto")
    _, meta = describe_model(source, DeviceConfig())
    placement = place(meta, resident=0.0)
    assert not placement.is_resident

    def forbid_pack(*_: object, **__: object) -> None:
        raise AssertionError("AYPK01 cache must be skipped for non-resident placements")

    monkeypatch.setattr(loader, "load_model_from_aypk", forbid_pack)
    monkeypatch.setattr(loader, "TeePackWriter", forbid_pack)
    model = load_model(source, DeviceConfig(), placement=placement)
    assert model is not None


@pytest.mark.unit
def test_residency_and_pack_verify_configs_and_cli() -> None:
    """HostMemoryConfig/ModelSourceConfig validate new modes and CLI exposes both flags."""
    from ayaka.configs.host_memory import HostMemoryConfig
    from ayaka.core.errors import ConfigError
    from ayaka.entrypoints.cli._flags import build_parser

    for mode in ("auto", "resident", "prefetch", "mmap"):
        assert HostMemoryConfig(weight_residency=cast("Any", mode)).weight_residency == mode
    with pytest.raises(ConfigError):
        HostMemoryConfig(weight_residency=cast("Any", "invalid"))
    for verify in ("auto", "header", "full"):
        assert ModelSourceConfig("m", pack_verify=cast("Any", verify)).pack_verify == verify
    with pytest.raises(ConfigError):
        ModelSourceConfig("m", pack_verify=cast("Any", "invalid"))

    args = build_parser().parse_args(
        ["run", "some/model", "--weight-residency", "mmap", "--pack-verify", "full"]
    )
    assert args.weight_residency == "mmap"
    assert args.pack_verify == "full"


@pytest.mark.unit
def test_advise_dontneed_range_shrinks_inward(monkeypatch: pytest.MonkeyPatch) -> None:
    """4 KiB inward shrinking drops only complete pages strictly inside an expert slab."""
    from ayaka.utils import mmap_utils

    calls: list[tuple[int, int]] = []

    def fake_dontneed(_mapping: Any, offset: int = 0, length: int = 0) -> bool:
        calls.append((offset, length))
        return True

    monkeypatch.setattr(mmap_utils, "advise_dontneed", fake_dontneed)
    slab_bytes = 3_146_496  # Qwen3.6-35B-A3B-FP8 expert slab (% 4096 = 768)
    # Expert 0 at offset 0: [0, 3_146_496) -> [0, 3_145_728) = 768 pages
    assert mmap_utils.advise_dontneed_range(cast("Any", object()), 0, slab_bytes) == 768 * 4096
    # Expert 1 at offset 3_146_496: [3_146_496, 6_292_992) -> [3_149_824, 6_291_456) = 767 pages
    assert (
        mmap_utils.advise_dontneed_range(cast("Any", object()), slab_bytes, 2 * slab_bytes)
        == 767 * 4096
    )
    # Sub-page range releases nothing and never calls madvise.
    assert mmap_utils.advise_dontneed_range(cast("Any", object()), 100, 3900) == 0
    assert calls == [(0, 768 * 4096), (3_149_824, 767 * 4096)]


@pytest.mark.unit
def test_pack_verify_modes_and_weight_residency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pack_verify='full' checks mmap views, 'header' skips CRC, and residency selects mode."""
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    directory = write_random_checkpoint(tmp_path / "ckpt", "hybrid_moe", dtype=torch.bfloat16)
    path = pack_checkpoint(directory, compute_dtype=DType.FP32, fsync=False).output_path

    # Load clean mmap + prefetch modes.
    mmap_model = load_model(
        ModelSourceConfig(str(directory), offline=True, pack_cache="require", pack_verify="full"),
        DeviceConfig(),
        weight_residency="mmap",
    )
    assert getattr(mmap_model, "_aypk_mmap_lease", None) is not None
    prefetch_model = load_model(
        ModelSourceConfig(str(directory), offline=True, pack_cache="require", pack_verify="auto"),
        DeviceConfig(),
        weight_residency="prefetch",
    )
    assert getattr(prefetch_model, "_aypk_mmap_lease", None) is not None
    resident_model = load_model(
        ModelSourceConfig(str(directory), offline=True, pack_cache="require", pack_verify="auto"),
        DeviceConfig(),
        weight_residency="resident",
    )
    assert getattr(resident_model, "_aypk_mmap_lease", None) is None

    # Corrupt 1 byte in a payload tensor.
    with AypkFile(path) as packed:
        entry = max(packed.tensors.values(), key=lambda e: e.nbytes)
    _flip(path, entry.offset + entry.nbytes // 2)

    # full detects corruption even in mmap mode.
    with pytest.raises(ModelLoadError, match="do not match their checksum"):
        load_model(
            ModelSourceConfig(
                str(directory), offline=True, pack_cache="require", pack_verify="full"
            ),
            DeviceConfig(),
            weight_residency="mmap",
        )
    # header skips payload CRC32 even in resident mode.
    del mmap_model, prefetch_model, resident_model
    loaded_unchecked = load_model(
        ModelSourceConfig(str(directory), offline=True, pack_cache="require", pack_verify="header"),
        DeviceConfig(),
        weight_residency="resident",
    )
    assert loaded_unchecked is not None


@pytest.mark.unit
def test_expert_slab_roundtrip_and_spec_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AYPK_LAYOUT_EXPERT_SLAB = 5 loads bit-exact in resident & mmap modes and rejects drift."""
    from ayaka.weights.aypk import AYPK_LAYOUT_EXPERT_SLAB, EXPERT_SLAB_SUFFIX

    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    source = _write_fp8(tmp_path / "ckpt")
    report = pack_checkpoint(source.model, compute_dtype=DType.FP32, fsync=False, expert_slab=True)
    with AypkFile(report.output_path) as packed:
        slab_entries = [e for e in packed.tensors.values() if e.name.endswith(EXPERT_SLAB_SUFFIX)]
        assert slab_entries
        assert all(e.layout == AYPK_LAYOUT_EXPERT_SLAB for e in slab_entries)
        assert isinstance(packed.metadata.get("expert_slab_spec"), dict)

    direct = load_model(source, DeviceConfig(), offload_experts_to_cpu=True)
    for residency in ("resident", "mmap"):
        loaded = load_model(
            ModelSourceConfig(source.model, offline=True, pack_cache="require"),
            DeviceConfig(),
            offload_experts_to_cpu=True,
            weight_residency=cast("Any", residency),
        )
        _assert_same_experts(loaded, direct)
        for ours, ref in zip(_blocks(loaded), _blocks(direct), strict=True):
            assert ours.experts.host_slab is not None
            ours_s, ref_s = ours.expert_scales(), ref.expert_scales()
            assert ours_s is not None
            assert ref_s is not None
            for left, right in zip(ours_s, ref_s, strict=True):
                assert torch.equal(left, right)

    # Flip 1 byte in slab entry -> resident CRC check refuses it.
    with AypkFile(report.output_path) as packed:
        first_slab = next(e for e in packed.tensors.values() if e.name.endswith(EXPERT_SLAB_SUFFIX))
    _flip(report.output_path, first_slab.offset + first_slab.nbytes // 2)
    with pytest.raises(ModelLoadError, match="do not match their checksum"):
        load_model(
            ModelSourceConfig(source.model, offline=True, pack_cache="require"),
            DeviceConfig(),
            offload_experts_to_cpu=True,
            weight_residency="resident",
        )

    # Rewrite with corrupted expert_slab_spec metadata -> rejected before binding.
    bad_path = tmp_path / "bad_spec.ayaka"
    with AypkFile(report.output_path) as packed:
        entries = [
            (e.name, e.dtype, e.shape, e.layout, bytes(packed.read(e.name)))
            for e in packed.tensors.values()
        ]
        bad_meta = dict(packed.metadata)
        bad_spec = dict(bad_meta["expert_slab_spec"])
        bad_spec["slab_bytes"] = int(bad_spec["slab_bytes"]) + 64
        bad_meta["expert_slab_spec"] = bad_spec
        key = packed.source_sha256
    write_aypk(bad_path, entries, source_sha256=key, metadata=bad_meta, fsync=False)
    _, model = describe_model(source, DeviceConfig())
    ExpertSlabs(model, allocate=_pageable)
    store = model.weight_store
    assert store is not None
    _materialize_others(model, store)
    with pytest.raises(ModelLoadError, match="expert_slab_spec"):
        load_model_from_aypk(model, bad_path)


def _assert_computes_as(loaded: Any, expected: Any) -> None:
    """The experts are the same matrices in the same place, and a block gives the same output."""
    for ours, reference in zip(_blocks(loaded), _blocks(expected), strict=True):
        like = reference.experts.stacked()[0]
        for left, right in zip(ours.experts.stacked(), reference.experts.stacked(), strict=True):
            assert (left.dtype, left.device) == (right.dtype, right.device)
            assert torch.equal(left, right)
        rows = torch.randn(5, ours.experts.hidden_size, dtype=like.dtype, device=like.device)
        assert torch.equal(ours(rows), reference(rows))


def _check_resident_experts(tmp_path: Path, device: DeviceConfig, kind: str, tee: bool) -> None:
    """Experts that are not offloaded belong to the device, also when they come out of a pack."""
    if kind == "fp8":
        directory = _write_fp8(tmp_path / "ckpt").model
    else:
        directory = str(write_random_checkpoint(tmp_path / "ckpt", kind, dtype=torch.bfloat16))
    expected = load_model(ModelSourceConfig(directory, offline=True), device)
    if tee:
        source = ModelSourceConfig(directory, offline=True, pack_cache="auto")
        cast("Any", load_model(source, device))._aypk_build_handle.wait()
    else:
        pack_checkpoint(directory, compute_dtype=device.dtype, fsync=False, offload_experts=False)
    source = ModelSourceConfig(directory, offline=True, pack_cache="require")
    for residency in ("auto", "mmap"):
        loaded = load_model(source, device, weight_residency=cast("Any", residency))
        _assert_computes_as(loaded, expected)


_RESIDENT = pytest.mark.parametrize(
    ("kind", "tee"), [("hybrid_moe", False), ("hybrid_moe", True), ("fp8", False)]
)


@pytest.mark.unit
@_RESIDENT
def test_resident_experts_come_out_of_a_pack_as_out_of_the_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, tee: bool
) -> None:
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    _check_resident_experts(tmp_path, DeviceConfig(), kind, tee)


@pytest.mark.gpu
@_RESIDENT
def test_resident_experts_come_out_of_a_pack_onto_the_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, tee: bool
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(packer, "STRIPE_BYTES", 300_000)  # a few experts at a time
    device = DeviceConfig(device="cuda", dtype=DType.BF16, backends=("torch",))
    _check_resident_experts(tmp_path, device, kind, tee)


@pytest.mark.unit
def test_expanded_experts_are_not_packed_and_a_pack_of_them_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once multiplied by their scales, 8-bit experts cannot be written back to a pack.

    Such packs were written with scales of zero and valid checksums; they still lie in caches.
    """
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    directory = _write_fp8(tmp_path / "ckpt").model
    auto = ModelSourceConfig(directory, offline=True, pack_cache="auto")
    expected = load_model(auto, DeviceConfig())
    assert not hasattr(expected, "_aypk_build_handle")
    assert not list((tmp_path / "cache").rglob("*.ayaka"))

    path = pack_checkpoint(
        directory, compute_dtype=DType.FP32, fsync=False, offload_experts=False
    ).output_path
    with AypkFile(path) as packed:
        spec = packed.metadata["expert_slab_spec"]
        scales = ((spec["gate_up_scale_at"], 8), (spec["down_scale_at"], 4))
        entries: list[Any] = []
        for entry in packed.tensors.values():
            payload = bytearray(packed.read(entry.name))
            if entry.name == "layers.1.mlp.experts.__slab__":
                for row in range(0, entry.nbytes, spec["slab_bytes"]):
                    for first, size in scales:
                        payload[row + first : row + first + size] = bytes(size)
            entries.append((entry.name, entry.dtype, entry.shape, entry.layout, bytes(payload)))
        metadata, key = dict(packed.metadata), packed.source_sha256
    write_aypk(path, entries, source_sha256=key, metadata=metadata, fsync=False)
    with pytest.raises(ModelLoadError, match=r"every scale of layers\.1\.mlp"):
        load_model(ModelSourceConfig(directory, offline=True, pack_cache="require"), DeviceConfig())
    _assert_computes_as(load_model(auto, DeviceConfig()), expected)


@pytest.mark.unit
@pytest.mark.parametrize("defect", ["shape", "missing", "slab"])
def test_a_refused_pack_leaves_the_model_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    """Everything in the table is checked first, so the last entry can still refuse the file."""
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    directory = write_random_checkpoint(tmp_path / "ckpt", "hybrid_moe", dtype=torch.bfloat16)
    source = ModelSourceConfig(str(directory), offline=True)
    path = pack_checkpoint(directory, compute_dtype=DType.FP32, fsync=False).output_path
    with AypkFile(path) as packed:
        entries: list[Any] = [
            (e.name, e.dtype, e.shape, e.layout, bytes(packed.read(e.name)))
            for e in sorted(packed.tensors.values(), key=lambda e: e.offset)
        ]
        metadata, key = dict(packed.metadata), packed.source_sha256
    # The slabs come first in the file, and the tensors after them are what a defect is put in.
    last = next(i for i in reversed(range(len(entries))) if len(entries[i][2]) == 2)
    name, dtype, shape, layout, payload = entries[last]
    if defect == "missing":
        del entries[last]
    elif defect == "shape":
        entries[last] = (name, dtype, shape[::-1], layout, payload)
        assert shape[0] != shape[1]
    else:
        last = max(i for i, entry in enumerate(entries) if entry[0].endswith("__slab__"))
        slab, dtype, shape, layout, payload = entries[last]
        entries[last] = (slab, dtype, (shape[0] // 2, shape[1] * 2), layout, payload)
    write_aypk(path, entries, source_sha256=key, metadata=metadata, fsync=False)

    model = load_model(source, DeviceConfig())
    before = {name: (id(p), p.clone()) for name, p in model.named_parameters()}
    with pytest.raises(ModelLoadError):
        load_model_from_aypk(model, path, zero_copy_host_params=before.keys())
    after = dict(model.named_parameters())
    assert after.keys() == before.keys()
    for name, (identity, value) in before.items():
        assert id(after[name]) == identity
        assert torch.equal(after[name], value)
    assert all(block.experts.host_slab is None for block in _blocks(model))


@pytest.mark.unit
def test_aypk_build_handle_progress_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AypkBuildHandle reports progress and cancels cleanly without leaving corrupt artifacts."""
    from ayaka.core.errors import CancelledError
    from ayaka.model_loader.aypk_builder import start_aypk_build

    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    source = _write_fp8(tmp_path / "ckpt")
    out = tmp_path / "out.ayaka"
    handle = start_aypk_build(source.model, out, compute_dtype=DType.FP32, fsync=False)
    report = handle.wait()
    prog = handle.progress()
    assert prog.state == "done"
    assert prog.tensors_done == prog.tensors_total > 0
    assert report.output_path == out
    assert out.is_file()

    out2 = tmp_path / "cancelled.ayaka"
    handle2 = start_aypk_build(source.model, out2, compute_dtype=DType.FP32, fsync=False)
    handle2.cancel()
    import contextlib

    with contextlib.suppress(CancelledError, ModelLoadError):
        handle2.wait()
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.unit
def test_streaming_tee_pack_matches_standalone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streaming Tee-Pack produces a valid cache readable by pack_cache='require'."""
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    source = _write_fp8(tmp_path / "ckpt")
    auto_src = ModelSourceConfig(source.model, offline=True, pack_cache="auto")
    first = load_model(auto_src, DeviceConfig(), offload_experts_to_cpu=True)
    handle = getattr(first, "_aypk_build_handle", None)
    assert handle is not None
    report = handle.wait()
    assert report.output_path.is_file()
    second = load_model(
        ModelSourceConfig(source.model, offline=True, pack_cache="require"),
        DeviceConfig(),
        offload_experts_to_cpu=True,
        weight_residency="mmap",
    )
    _assert_same_experts(second, first)


@pytest.mark.unit
def test_tee_pack_finalize_is_non_blocking_with_sliced_pieces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TeePackWriter hands off slabs without blocking load_model even under slow disk writes."""
    import threading
    import time

    from ayaka.model_loader import aypk_builder

    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(loader, "STRIPE_BYTES", 2048)
    source = _write_fp8(tmp_path / "ckpt")
    gate = threading.Event()
    orig_pwrite = aypk_builder._pwrite_all  # pyright: ignore[reportPrivateUsage]
    blocked_once = False

    def gated_pwrite(fd: int, data: memoryview, offset: int, **kwargs: Any) -> None:
        nonlocal blocked_once
        # Block only when the background writer starts flushing a MoE slab (> 64 KiB).
        if data.nbytes >= 65536 and not blocked_once:
            blocked_once = True
            gate.wait(timeout=5.0)
        orig_pwrite(fd, data, offset, **kwargs)

    monkeypatch.setattr(aypk_builder, "_pwrite_all", gated_pwrite)
    auto_src = ModelSourceConfig(source.model, offline=True, pack_cache="auto")
    t0 = time.monotonic()
    first = load_model(auto_src, DeviceConfig(), offload_experts_to_cpu=True)
    load_elapsed = time.monotonic() - t0
    handle = getattr(first, "_aypk_build_handle", None)
    assert handle is not None
    # load_model returned without waiting on the blocked background slab write.
    assert load_elapsed < 2.0
    gate.set()
    report = handle.wait(timeout=10.0)
    assert blocked_once
    assert report.output_path.is_file()
    second = load_model(
        ModelSourceConfig(source.model, offline=True, pack_cache="require", pack_verify="full"),
        DeviceConfig(),
        offload_experts_to_cpu=True,
        weight_residency="resident",
    )
    _assert_same_experts(second, first)


@pytest.mark.unit
def test_tee_pack_pause_resume_and_error_unblocks_enqueue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pause/resume gates writes cleanly and writer failure never deadlocks _stream()."""
    from ayaka.model_loader import aypk_builder

    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    source = _write_fp8(tmp_path / "ckpt")
    auto_src = ModelSourceConfig(source.model, offline=True, pack_cache="auto")

    # 1. Writer error during streaming unblocks _enqueue() and leaves no corrupt cache file.
    def boom_pwrite(fd: int, data: memoryview, offset: int, **kwargs: Any) -> None:
        raise OSError("simulated disk full")

    monkeypatch.setattr(aypk_builder, "_pwrite_all", boom_pwrite)
    loaded = load_model(auto_src, DeviceConfig(), offload_experts_to_cpu=True)
    handle = getattr(loaded, "_aypk_build_handle", None)
    assert handle is not None
    with pytest.raises(OSError, match="simulated disk full"):
        handle.wait(timeout=5.0)
    assert handle.progress().state == "failed"
    assert not list((tmp_path / "cache" / "packed").glob("*.ayaka"))

    # 2. Pause/resume: wait() automatically resumes a paused handle without deadlocking.
    monkeypatch.undo()
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache2"))
    model = load_model(auto_src, DeviceConfig(), offload_experts_to_cpu=True)
    handle2 = getattr(model, "_aypk_build_handle", None)
    assert handle2 is not None
    handle2.pause()
    report = handle2.wait(timeout=10.0)
    assert report.output_path.is_file()


@pytest.mark.gpu
def test_expert_dma_bounce_buffer_unpinned_mmap_slab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unpinned mmap host_slab activates ExpertDma 2-chunk bounce buffer cleanly on CUDA."""
    from ayaka.memory import _native_paged_pool as native_pool

    if not torch.cuda.is_available() or not native_pool.replay_available():
        pytest.skip("CUDA or native replay library unavailable")
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    source = _write_fp8(tmp_path / "ckpt")
    pack_checkpoint(source.model, compute_dtype=DType.BF16, fsync=False, expert_slab=True)
    dev = DeviceConfig(device="cuda", dtype=DType.BF16, backends=("torch",))
    mmap_model = load_model(
        ModelSourceConfig(source.model, offline=True, pack_cache="require"),
        dev,
        offload_experts_to_cpu=True,
        weight_residency="mmap",
    )
    pinned_model = load_model(
        ModelSourceConfig(source.model, offline=True, pack_cache="require"),
        dev,
        offload_experts_to_cpu=True,
        weight_residency="resident",
    )
    m_block = _blocks(mmap_model)[0]
    p_block = _blocks(pinned_model)[0]
    assert m_block.experts.host_slab is not None
    assert not m_block.experts.host_slab.is_pinned()
    assert p_block.experts.host_slab is not None
    assert p_block.experts.host_slab.is_pinned()
    pool = _fp8_pool(_blocks(mmap_model), "cuda", torch.bfloat16)
    assert pool._expert_dma is not None  # pyright: ignore[reportPrivateUsage]
    assert native_pool.expert_dma_set_bounce(pool._expert_dma, True)  # pyright: ignore[reportPrivateUsage]
    assert native_pool.expert_dma_set_bounce(pool._expert_dma, False)  # pyright: ignore[reportPrivateUsage]
