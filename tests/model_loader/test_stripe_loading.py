"""A model holds the same weights however its checkpoint is cut into reads."""

from __future__ import annotations

import hashlib
import struct
from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.core.errors import ModelLoadError  # noqa: E402
from ayaka.model_loader import loader, packer  # noqa: E402
from ayaka.model_loader.loader import load_model  # noqa: E402
from ayaka.model_loader.packer import pack_checkpoint  # noqa: E402
from ayaka.model_loader.stream import for_each_with_buffer  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.utils.shard_file import ShardFile  # noqa: E402
from gpt2_support import hf_state, write_checkpoint  # noqa: E402
from gpt2_support import tiny_config as tiny_gpt2  # noqa: E402
from placement_support import place, write_random_checkpoint  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

#: Architecture, and whether its experts are stacked: transposed, tied, fused and routed weights.
CHECKPOINTS = (
    ("gpt2", False),
    ("llama", False),
    ("qwen3_moe", False),
    ("hybrid_moe", False),
    ("hybrid_moe", True),
)


def _write(directory: Path, name: str, stacked: bool) -> ModelSourceConfig:
    if name == "gpt2":
        config = tiny_gpt2()
        write_checkpoint(directory, hf_state(config, seed=3), config)
    else:
        write_random_checkpoint(directory, name, stacked=stacked, dtype=torch.bfloat16)
    return ModelSourceConfig(str(directory), offline=True)


def _weights(model: Any) -> dict[str, Any]:
    from ayaka.layers.ffn.moe import MoEBlock

    found = {name: parameter.clone() for name, parameter in model.named_parameters()}
    for prefix, mod in model.named_modules():
        if isinstance(mod, MoEBlock) and mod.experts.host_slab is not None:
            gu, dn = mod.experts.stacked()
            found[f"{prefix}.experts.gate_up_proj"] = gu.reshape(
                -1, mod.experts.hidden_size
            ).clone()
            found[f"{prefix}.experts.down_proj"] = dn.reshape(
                -1, mod.experts.intermediate_size
            ).clone()
    return found


def _assert_equal(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert torch.equal(actual[name], value), name


def _small_stripes(monkeypatch: pytest.MonkeyPatch, limit: int = 777) -> None:
    for module in (loader, packer):
        monkeypatch.setattr(module, "STRIPE_BYTES", limit)
    monkeypatch.setattr(loader, "_PARALLEL_STREAM_MIN_BYTES", 0)


@pytest.mark.parametrize(("name", "stacked"), CHECKPOINTS)
def test_many_small_stripes_give_what_one_large_one_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, stacked: bool
) -> None:
    source = _write(tmp_path, name, stacked)
    expected = _weights(load_model(source, DeviceConfig(), max_workers=1))
    files = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in tmp_path.iterdir()}
    times = {path: path.stat().st_mtime_ns for path in files}
    _small_stripes(monkeypatch)
    _assert_equal(_weights(load_model(source, DeviceConfig())), expected)
    # Reading a checkpoint must not write to it.
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()} == files
    assert {path: path.stat().st_mtime_ns for path in files} == times


@pytest.mark.parametrize("padding", range(1, 8))
def test_tensors_may_start_at_any_byte(tmp_path: Path, padding: int) -> None:
    """The format pads its header to 8 bytes, but nothing makes a writer do so."""
    source = _write(tmp_path, "llama", stacked=False)
    expected = _weights(load_model(source, DeviceConfig()))
    for path in tmp_path.glob("*.safetensors"):
        raw = path.read_bytes()
        (length,) = struct.unpack("<Q", raw[:8])
        header = raw[8 : 8 + length] + b" " * padding
        path.write_bytes(struct.pack("<Q", len(header)) + header + raw[8 + length :])
    _assert_equal(_weights(load_model(source, DeviceConfig())), expected)


@pytest.mark.parametrize("stacked", [False, True])
def test_experts_that_stay_in_the_file_are_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stacked: bool
) -> None:
    source = _write(tmp_path, "hybrid_moe", stacked)
    _, meta = loader.describe_model(source, DeviceConfig())
    _small_stripes(monkeypatch, limit=1)  # so that a piece never spans two experts by accident
    read = ShardFile.read_into
    total = 0

    def count(self: ShardFile, view: memoryview, offset: int) -> None:
        nonlocal total
        total += len(view)
        read(self, view, offset)

    monkeypatch.setattr(ShardFile, "read_into", count)
    in_ram = load_model(source, DeviceConfig(), placement=place(meta, resident=0.0), max_workers=1)
    everything, total = total, 0
    placement = place(meta, resident=0.0, in_file=1.0)
    load_model(source, DeviceConfig(), placement=placement, max_workers=1)
    assert in_ram is not None
    # The file holds BF16 and the placement counts FP32, twice as much.
    assert everything - total >= placement.file_bytes // 2 > 0


def test_a_pack_is_read_in_pieces_and_still_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    source = _write(tmp_path / "ckpt", "hybrid_moe", stacked=False)
    expected = _weights(load_model(source, DeviceConfig()))
    path = pack_checkpoint(source.model, compute_dtype=DType.FP32, fsync=False).output_path
    _small_stripes(monkeypatch)

    def load() -> Any:
        _, model = loader.describe_model(source, DeviceConfig())
        model.to_empty(device="cpu")
        packer.load_model_from_aypk(model, path)
        return model

    _assert_equal(_weights(load()), expected)
    with path.open("r+b") as handle:
        handle.seek(-1, 2)
        last = handle.read(1)[0]
        handle.seek(-1, 2)
        handle.write(bytes([last ^ 1]))
    with pytest.raises(ModelLoadError, match="do not match their checksum"):
        load()


def test_a_file_that_ends_early_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _write(tmp_path, "llama", stacked=False)
    read = ShardFile.read_into

    def end_early(self: ShardFile, view: memoryview, offset: int) -> None:
        read(self, view, offset + 2**40)

    monkeypatch.setattr(ShardFile, "read_into", end_early)
    with pytest.raises(ModelLoadError, match=r"\.safetensors: cannot read .* the file ends"):
        load_model(source, DeviceConfig())


def test_the_first_error_stops_the_other_readers() -> None:
    begun: list[int] = []

    def work(item: int, buffer: Any) -> None:
        begun.append(item)
        assert buffer.numel() >= 100
        if item == 3:
            raise ValueError("item 3")

    with pytest.raises(ValueError, match="item 3"):
        for_each_with_buffer(
            range(10_000), work, buffer_bytes=100, page_locked=False, max_workers=4
        )
    assert len(begun) < 10_000


def test_no_items_need_no_buffers() -> None:
    def refuse(*_: object) -> None:
        raise AssertionError("there is nothing to do")

    assert for_each_with_buffer([], refuse, buffer_bytes=2**40, page_locked=False) == 0


@pytest.mark.parametrize("stacked", [False, True])
def test_parallel_expert_slab_streaming_matches_single_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stacked: bool
) -> None:
    """Lock-free WeightStore writes across threads match single-threaded loading bit-for-bit."""
    from ayaka.layers.ffn.moe import MoEBlock
    from ayaka.model_loader.placed import ExpertSlabs

    source = _write(tmp_path, "hybrid_moe", stacked)
    _small_stripes(monkeypatch)

    def load_into_slabs(workers: int) -> list[Any]:
        directory, model = loader.describe_model(source, DeviceConfig())
        bound, manifest = loader._bind(model, directory)
        slabs = ExpertSlabs(
            model, allocate=lambda rows, size: torch.empty((rows, size), dtype=torch.uint8)
        )
        store = model.weight_store
        assert store is not None
        for prefix, module in model.named_modules():
            for local, param in list(module.named_parameters(recurse=False)):
                name = f"{prefix}.{local}" if prefix else local
                if not store.holds(name):
                    module.register_parameter(
                        local, torch.nn.Parameter(torch.empty_like(param, device="cpu"))
                    )
        model.tie_weights()
        loader._stream(model, bound, manifest=manifest, max_workers=workers)
        slabs.install()
        blocks = [m for m in model.modules() if isinstance(m, MoEBlock)]
        return [tuple(t.clone() for t in b.experts.stacked()) for b in blocks]

    expected = load_into_slabs(1)
    actual = load_into_slabs(4)
    assert len(actual) == len(expected) > 0
    for ours, ref in zip(actual, expected, strict=True):
        for left, right in zip(ours, ref, strict=True):
            assert torch.equal(left, right)


def test_stream_opens_each_shard_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Persistent ShardFile handles avoid reopening the same file for every stripe."""
    source = _write(tmp_path, "llama", stacked=False)
    _small_stripes(monkeypatch, limit=512)
    opened: list[Path] = []
    real_shard = ShardFile

    def track(path: Path, *, size: int | None = None) -> ShardFile:
        opened.append(path)
        return real_shard(path, size=size)

    monkeypatch.setattr(loader, "ShardFile", track)
    load_model(source, DeviceConfig(), max_workers=2)
    shards = set(tmp_path.glob("*.safetensors"))
    assert len(opened) == len(shards)
    assert set(opened) == shards


def test_pinned_ring_buffers_are_released_on_completion_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ZeroBouncePinnedRing is always closed whether workers finish or raise."""
    from ayaka.memory.pinned_ring import ZeroBouncePinnedRing
    from ayaka.model_loader import stream

    closed = 0

    class TrackingRing(ZeroBouncePinnedRing):
        def close(self) -> None:
            nonlocal closed
            closed += 1
            super().close()

    monkeypatch.setattr(stream, "ZeroBouncePinnedRing", TrackingRing)
    stream.for_each_with_buffer(range(4), lambda *_: None, buffer_bytes=4096, page_locked=True)
    assert closed >= 1
    before = closed

    def boom(item: int, _: Any) -> None:
        if item == 1:
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        stream.for_each_with_buffer(range(4), boom, buffer_bytes=4096, page_locked=True)
    assert closed > before


def test_write_raw_rows_bf16_to_fp32_matches_torch_bits(tmp_path: Path) -> None:
    """BF16 -> FP32 bit-shift conversion matches torch bit-for-bit across special values."""
    from ayaka.layers.ffn.moe import MoEBlock
    from ayaka.model_loader.placed import ExpertSlabs

    source = _write(tmp_path, "hybrid_moe", stacked=False)
    _, model = loader.describe_model(source, DeviceConfig(dtype=DType.FP32))
    slabs = ExpertSlabs(
        model, allocate=lambda rows, size: torch.empty((rows, size), dtype=torch.uint8)
    )
    store = model.weight_store
    assert store is not None
    param_name = sorted(
        n for n, _ in model.named_parameters() if store.holds(n) and n.endswith(".gate_up_proj")
    )[0]
    param_meta = dict(model.named_parameters())[param_name]
    rows, cols = int(param_meta.shape[0]), int(param_meta.shape[1])

    special = torch.tensor(
        [0.0, -0.0, 1.0, -1.5, 1e-38, -1e-40, 3.3895e38, float("inf"), float("-inf"), float("nan")],
        dtype=torch.bfloat16,
    )
    total = rows * cols
    values = special.repeat((total + special.numel() - 1) // special.numel())[:total]
    raw_bytes = values.view(torch.uint8)
    # Place at an odd (unaligned) byte offset to confirm unaligned source handling.
    unaligned_offset = 1
    buffer = torch.zeros(unaligned_offset + raw_bytes.numel(), dtype=torch.uint8)
    buffer[unaligned_offset:] = raw_bytes

    store.write_raw_rows(param_name, 0, buffer, unaligned_offset, raw_bytes.numel(), torch.bfloat16)
    slabs.install()
    block = next(m for m in model.modules() if isinstance(m, MoEBlock))
    got = block.experts.stacked()[0].reshape(-1)
    expected = values.to(torch.float32)
    assert torch.equal(got.view(torch.int32), expected.view(torch.int32))
