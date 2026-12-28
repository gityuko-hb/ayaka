"""Experts that stream straight into one slab per layer are the ones a second copy would give."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, cast

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.core.errors import ModelLoadError  # noqa: E402
from ayaka.layers.ffn.moe import MoEBlock  # noqa: E402
from ayaka.memory.expert_pool import PagedExpertPool  # noqa: E402
from ayaka.model_loader import loader  # noqa: E402
from ayaka.model_loader.loader import describe_model, load_model  # noqa: E402
from ayaka.model_loader.placed import ExpertSlabs  # noqa: E402
from ayaka.model_loader.source import resolve_source  # noqa: E402
from ayaka.models.registry import resolve_model  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.weights.aypk import AypkFile  # noqa: E402
from ayaka.weights.quant import read_quant_format  # noqa: E402
from fp8_support import fp8_data  # noqa: E402
from gpt2_support import tensor_data  # noqa: E402
from placement_support import tiny_config, write_random_checkpoint  # noqa: E402
from safetensors_files import write_safetensors  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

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


def _fill_slabs(source: ModelSourceConfig) -> Any:
    """The model with its experts in slabs, whatever the machine would have decided."""
    device = DeviceConfig()
    _, model = describe_model(source, device)
    bound, manifest = loader._bind(model, resolve_source(source))
    slabs = ExpertSlabs(model, allocate=_pageable)
    store = model.weight_store
    assert store is not None
    for prefix, module in cast("Iterable[tuple[str, Any]]", model.named_modules()):
        for local, parameter in list(module.named_parameters(recurse=False)):
            if not store.holds(f"{prefix}.{local}"):
                memory = torch.empty_like(parameter, device="cpu")
                module.register_parameter(local, torch.nn.Parameter(memory, requires_grad=False))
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
        load_model(packing, DeviceConfig(), offload_experts_to_cpu=True)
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
