"""A model holds the same weights however its checkpoint is cut into reads."""

from __future__ import annotations

import contextlib
import hashlib
import os
import struct
from typing import TYPE_CHECKING, Any, cast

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
    from collections.abc import Callable, Generator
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

    def track(path: Path, *, size: int | None = None, **kwargs: Any) -> ShardFile:
        opened.append(path)
        return real_shard(path, size=size, **kwargs)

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


def test_direct_io_reads_unaligned_offsets_and_eof_tail(tmp_path: Path) -> None:
    """4 KiB-aligned direct reads handle arbitrary unaligned offsets and short EOF tails."""
    from ayaka.memory.pinned_ring import ZeroBouncePinnedRing

    data = bytes((i * 131 + 17) & 0xFF for i in range(16384 + 137))
    path = tmp_path / "unaligned.bin"
    path.write_bytes(data)

    with (
        ZeroBouncePinnedRing(32768, slot_bytes=32768, register_cuda=False) as ring,
        ShardFile(path, size=len(data), direct=True) as sf,
    ):
        buf = ring.buffer
        assert buf.data_ptr() % 4096 == 0
        mv = memoryview(buf.numpy())
        for offset, nbytes in (
            (0, len(data)),
            (1, 5000),
            (7, 8192),
            (4095, 100),
            (4096, 4096),
            (12289, len(data) - 12289),
            (len(data) - 50, 50),
        ):
            start, end = sf.read_aligned_into(mv, buf.data_ptr(), offset, nbytes)
            assert bytes(mv[start:end]) == data[offset : offset + nbytes]


def test_direct_io_einval_falls_back_to_buffered_and_evicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An EINVAL/EOPNOTSUPP direct read falls back cleanly to buffered reads with cache drop."""
    import errno

    from ayaka.memory.pinned_ring import ZeroBouncePinnedRing

    data = bytes(range(256)) * 48
    path = tmp_path / "fallback.bin"
    path.write_bytes(data)
    attempts: list[tuple[int, int]] = []
    evicted: list[tuple[int, int]] = []

    with (
        ZeroBouncePinnedRing(16384, slot_bytes=16384, register_cuda=False) as ring,
        ShardFile(path, size=len(data)) as sf,
    ):

        def fail_direct(view: memoryview, _addr: int, offset: int) -> bool:
            attempts.append((offset, len(view)))
            raise OSError(errno.EINVAL, "O_DIRECT unsupported")

        def track_evict(offset: int, nbytes: int) -> None:
            evicted.append((offset, nbytes))

        # Simulate an active backend even on hosts without O_DIRECT or a native library.
        monkeypatch.setattr(sf, "_use_direct", True)
        monkeypatch.setattr(sf, "_read_direct_aligned_span", fail_direct)
        monkeypatch.setattr(sf, "evict_range", track_evict)
        mv = memoryview(ring.buffer.numpy())
        start, end = sf.read_aligned_into(mv, ring.buffer.data_ptr(), 13, 8192)
        assert attempts == [(0, 12288)]
        assert bytes(mv[start:end]) == data[13 : 13 + 8192]
        assert not sf.is_direct
        assert sf.drop_cache
        assert evicted == [(13, 8192)]


def test_drop_cache_calls_posix_fadvise_dontneed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Buffered ShardFile with drop_cache=True advises POSIX_FADV_DONTNEED."""
    import os

    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if not hasattr(os, "posix_fadvise") or dontneed is None:
        pytest.skip("posix_fadvise unavailable on this OS")

    calls: list[tuple[int, int, int]] = []

    def fake_fadvise(_fd: int, offset: int, length: int, advice: int) -> None:
        calls.append((offset, length, advice))

    monkeypatch.setattr(os, "posix_fadvise", fake_fadvise)
    path = tmp_path / "advise.bin"
    path.write_bytes(b"A" * 8192)
    buf = bytearray(4096)
    with ShardFile(path, size=8192, direct=False, drop_cache=True) as sf:
        sf.read_into(memoryview(buf), 1024)
    assert bytes(buf) == b"A" * 4096
    assert calls == [(1024, 4096, dontneed)]


def test_arena_open_readonly_preserves_file_and_rejects_writes(tmp_path: Path) -> None:
    """Native read-only arena I/O reads exact bytes, preserves metadata, and rejects writes."""
    import ctypes

    from ayaka.memory.pinned_ring import ZeroBouncePinnedRing
    from ayaka.utils.native_lib import load_native_kernels
    from ayaka.utils.shard_file import _AyakaIoBatchDesc, _bind_arena_ro

    lib = load_native_kernels()
    if lib is None or _bind_arena_ro() is None:
        pytest.skip("native ayaka_arena_open_readonly not built in this environment")

    data = bytes((i * 37 + 9) & 0xFF for i in range(16384))
    path = tmp_path / "arena_ro.bin"
    path.write_bytes(data)
    before_stat = path.stat()
    before_sha = hashlib.sha256(data).hexdigest()

    handle = ctypes.c_void_p()
    rc = int(lib.ayaka_arena_open_readonly(bytes(path), 64, 1, ctypes.byref(handle)))
    assert rc == 0
    assert handle.value
    try:
        with ZeroBouncePinnedRing(16384, slot_bytes=16384, register_cuda=False) as ring:
            read_desc = _AyakaIoBatchDesc(
                arena_offset=0,
                host_buf=ctypes.c_void_p(ring.buffer.data_ptr()),
                nbytes=16384,
                op=0,
                prio=1,
                flags=0,
            )
            assert int(lib.ayaka_arena_submit_batch(handle, ctypes.byref(read_desc), 1)) == 0
            assert bytes(memoryview(ring.buffer.numpy())) == data

            write_desc = _AyakaIoBatchDesc(
                arena_offset=0,
                host_buf=ctypes.c_void_p(ring.buffer.data_ptr()),
                nbytes=4096,
                op=1,
                prio=0,
                flags=0,
            )
            assert int(lib.ayaka_arena_submit_batch(handle, ctypes.byref(write_desc), 1)) == -5
    finally:
        lib.ayaka_arena_close(handle)

    after_stat = path.stat()
    assert after_stat.st_size == before_stat.st_size
    assert after_stat.st_mtime_ns == before_stat.st_mtime_ns
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before_sha


_PAGE = 4096


@contextlib.contextmanager
def _native_arena(path: Path) -> Generator[Callable[[list[tuple[int, int, int]]], int]]:
    """``submit([(offset, address, nbytes), ...])`` of one read-only native handle on ``path``."""
    import ctypes

    from ayaka.utils.shard_file import _AyakaIoBatchDesc, _bind_arena_ro

    lib = _bind_arena_ro()
    if lib is None:
        pytest.skip("native ayaka_arena_open_readonly not built in this environment")
    handle = ctypes.c_void_p()
    assert lib.ayaka_arena_open_readonly(bytes(path), 64, 1, ctypes.byref(handle)) == 0

    def submit(reads: list[tuple[int, int, int]]) -> int:
        batch = (_AyakaIoBatchDesc * len(reads))(
            *(_AyakaIoBatchDesc(at, address, size, 0, 1, 0) for at, address, size in reads)
        )
        return int(lib.ayaka_arena_submit_batch(handle, batch, len(reads)))

    try:
        yield submit
    finally:
        lib.ayaka_arena_close(handle)


@pytest.mark.parametrize("left", [0, _PAGE, 2 * _PAGE + 100])
def test_a_native_read_that_ends_early_is_an_error(tmp_path: Path, left: int) -> None:
    """The kernel reports a short read as a success with fewer bytes, not as an error."""
    from ayaka.memory.pinned_ring import ZeroBouncePinnedRing

    path = tmp_path / "shrinks.bin"
    path.write_bytes(bytes(range(1, 65)) * 256)  # four pages without a zero byte
    with (
        ZeroBouncePinnedRing(4 * _PAGE, slot_bytes=4 * _PAGE, register_cuda=False) as ring,
        _native_arena(path) as submit,
    ):
        address = ring.buffer.data_ptr()
        os.truncate(path, left)
        assert submit([(0, address, 4 * _PAGE)]) != 0
        if left >= _PAGE:  # the handle still reads what is there
            ring.buffer.zero_()
            assert submit([(0, address, _PAGE)]) == 0
            assert bytes(memoryview(ring.buffer.numpy())[:_PAGE]) == path.read_bytes()[:_PAGE]


def test_a_failed_native_read_does_not_answer_for_the_next_one(tmp_path: Path) -> None:
    """Every completion of a failed batch is taken, or the next batch would be given the rest."""
    from ayaka.memory.pinned_ring import ZeroBouncePinnedRing

    path = tmp_path / "data.bin"
    data = bytes(range(256)) * 64
    path.write_bytes(data)
    nowhere = _PAGE  # an address that no process maps: reading to it fails in the kernel
    with (
        ZeroBouncePinnedRing(4 * _PAGE, slot_bytes=4 * _PAGE, register_cuda=False) as ring,
        _native_arena(path) as submit,
    ):
        address = ring.buffer.data_ptr()
        good = [(at, address + at, _PAGE) for at in range(0, 4 * _PAGE, _PAGE)]
        for _ in range(3):
            assert submit([(0, nowhere, _PAGE), *good[1:]]) != 0
            assert submit([(0, nowhere, _PAGE)]) != 0
        ring.buffer.zero_()
        assert submit(good) == 0
        assert bytes(memoryview(ring.buffer.numpy())) == data


def test_a_direct_handle_is_closed_after_its_last_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One reader gives up on direct reads while another one is still inside the native handle."""
    import ctypes
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from ayaka.memory.pinned_ring import ZeroBouncePinnedRing

    data = bytes(range(256)) * 32
    path = tmp_path / "shared.bin"
    path.write_bytes(data)
    slow_is_inside, other_gave_up = threading.Event(), threading.Event()
    inside = 0
    closed_with: list[int] = []

    class Native:
        """The first page reads slowly and well, the second one fails at once."""

        def ayaka_arena_submit_batch(self, _handle: Any, desc: Any, _count: Any) -> int:
            nonlocal inside
            read = desc._obj
            if read.arena_offset:
                assert slow_is_inside.wait(10)
                return -22
            inside += 1
            slow_is_inside.set()
            assert other_gave_up.wait(10)
            ctypes.memmove(read.host_buf, data[:_PAGE], _PAGE)
            inside -= 1
            return 0

        def ayaka_arena_close(self, _handle: Any) -> int:
            closed_with.append(inside)
            return 0

    with (
        ZeroBouncePinnedRing(2 * _PAGE, slot_bytes=_PAGE, register_cuda=False) as ring,
        ShardFile(path, size=len(data)) as file,
    ):
        monkeypatch.setattr(file, "_arena_lib", Native())
        monkeypatch.setattr(file, "_arena_handle", ctypes.c_void_p(1))
        monkeypatch.setattr(file, "_use_direct", True)

        def read(page: int) -> bytes:
            slot = ring.buffer[page * _PAGE : (page + 1) * _PAGE]
            view = memoryview(slot.numpy())
            start, end = file.read_aligned_into(view, slot.data_ptr(), page * _PAGE, _PAGE)
            if page:
                other_gave_up.set()
            return bytes(view[start:end])

        with ThreadPoolExecutor(2) as pool:
            assert b"".join(pool.map(read, range(2))) == data
        assert not file.is_direct
        assert closed_with == [0]
    assert closed_with == [0]


def test_close_waits_for_an_in_flight_fallback_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing a ShardFile during a direct read that falls back keeps ``_file`` open until done."""
    import ctypes
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from ayaka.memory.pinned_ring import ZeroBouncePinnedRing

    data = bytes(range(256)) * 16
    path = tmp_path / "closing.bin"
    path.write_bytes(data)
    inside_direct, close_called = threading.Event(), threading.Event()

    class FailingNative:
        def ayaka_arena_submit_batch(self, _handle: Any, _desc: Any, _count: Any) -> int:
            inside_direct.set()
            assert close_called.wait(10)
            return -22

        def ayaka_arena_close(self, _handle: Any) -> int:
            return 0

    file = ShardFile(path, size=len(data))
    monkeypatch.setattr(file, "_arena_lib", FailingNative())
    monkeypatch.setattr(file, "_arena_handle", ctypes.c_void_p(1))
    monkeypatch.setattr(file, "_use_direct", True)

    with ZeroBouncePinnedRing(_PAGE, slot_bytes=_PAGE, register_cuda=False) as ring:
        view = memoryview(ring.buffer.numpy())

        def reader() -> bytes:
            start, end = file.read_aligned_into(view, ring.buffer.data_ptr(), 0, _PAGE)
            return bytes(view[start:end])

        def closer() -> None:
            assert inside_direct.wait(10)
            file.close()
            close_called.set()

        with ThreadPoolExecutor(2) as pool:
            fut_r = pool.submit(reader)
            fut_c = pool.submit(closer)
            fut_c.result()
            assert fut_r.result() == data
    assert file._file.closed  # pyright: ignore[reportPrivateUsage]


@pytest.mark.gpu
def test_per_layer_finalize_weights_overlap_matches_sequential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overlapping W4A16 finalize_weights() in _stream() matches sequential repacking bit-exact."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from ayaka.layers.linear import Linear
    from ayaka.layers.quantization.w4a16 import W4A16Method
    from ayaka.ops.backend import load_backend
    from ayaka.weights.quant import QuantFormat

    ops = load_backend(("torch",), device="cuda", dtype=DType.FP16, head_dim=64)
    qfmt = QuantFormat(
        producer="awq",
        weight_dtype=DType.INT4,
        scale_layout="group",
        block=None,
        scale_name="scales",
        group_size=128,
        weight_name="qweight",
        zero_point_name="qzeros",
        symmetric=False,
        packing="awq",
    )
    method = W4A16Method(qfmt)

    def make_lin() -> Linear:
        return Linear(
            256,
            256,
            bias=False,
            ops=ops,
            dtype=torch.float16,
            device="cuda",
            quant=method,
        )

    torch.manual_seed(0)
    src_w = torch.randint(-1000, 1000, (256, 32), dtype=torch.int32)
    src_s = torch.randn((2, 256), dtype=torch.float16)
    src_z = torch.randint(0, 100, (2, 32), dtype=torch.int32)

    ref = make_lin()
    with torch.no_grad():
        ref.weight.copy_(src_w)
        assert ref.weight_scale is not None
        assert ref.weight_zero_point is not None
        ref.weight_scale.copy_(src_s)
        ref.weight_zero_point.copy_(src_z)
    ref.finalize_weights()

    # Run overlap trigger directly through loader._collect_finalize_modules contract.
    import tempfile
    from pathlib import Path

    from safetensors_files import write_safetensors

    class TwoLayerModel(torch.nn.Module):
        weight_store: Any = None

        def __init__(self) -> None:
            super().__init__()
            self.l0 = make_lin()
            self.l1 = make_lin()

        def row_target(self, _name: str) -> None:
            return None

        def stored_parts(self, _name: str) -> tuple[tuple[str, int], ...]:
            return ()

        def load_weight(self, name: str, tensor: Any) -> None:
            param = dict(self.named_parameters())[name]
            with torch.no_grad():
                param.copy_(tensor)

    from ayaka.weights.manifest import WeightManifest

    with tempfile.TemporaryDirectory() as d:
        entries = {}
        for prefix in ("l0", "l1"):
            for sfx, t, tok in (
                ("weight", src_w, "I32"),
                ("weight_scale", src_s, "F16"),
                ("weight_zero_point", src_z, "I32"),
            ):
                entries[f"{prefix}.{sfx}"] = (
                    tok,
                    tuple(t.shape),
                    t.view(torch.uint8).numpy().tobytes(),
                )
        write_safetensors(Path(d) / "model.safetensors", entries)
        manifest = WeightManifest.from_directory(Path(d))
        bound = dict(manifest)
        model = TwoLayerModel()
        events: list[str] = []
        orig_l0 = model.l0.finalize_weights
        orig_l1 = model.l1.finalize_weights

        def wrap_l0() -> None:
            events.append("finalize_l0")
            orig_l0()

        def wrap_l1() -> None:
            events.append("finalize_l1")
            orig_l1()

        model.l0.finalize_weights = wrap_l0  # type: ignore[method-assign]
        model.l1.finalize_weights = wrap_l1  # type: ignore[method-assign]
        orig_load = model.load_weight

        def wrap_load(name: str, tensor: Any) -> None:
            events.append(f"load:{name}")
            orig_load(name, tensor)

        model.load_weight = wrap_load  # type: ignore[method-assign]
        monkeypatch.setattr(loader, "STRIPE_BYTES", 1024)
        loader._stream(cast("Any", model), bound, manifest=manifest, max_workers=1, direct_io="off")
        assert "finalize_l0" in events
        assert "finalize_l1" in events
        # l0 finishes finalizing before l1 finishes loading all pieces.
        last_l1_load = max(i for i, e in enumerate(events) if e.startswith("load:l1."))
        assert events.index("finalize_l0") < last_l1_load
        assert torch.equal(model.l0.weight, ref.weight)
        assert torch.equal(model.l1.weight, ref.weight)
        assert model.l0.weight_scale is not None
        assert ref.weight_scale is not None
        assert torch.equal(model.l0.weight_scale, ref.weight_scale)
