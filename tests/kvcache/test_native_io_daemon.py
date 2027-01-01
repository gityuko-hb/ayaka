"""Phase 3 tests: C++ NativeIoDaemon, Binary Self-Rearming CUDA Graph Doorbell,
Contiguous <= 64 KiB Coalescing, and Hardware Castagnoli CRC32C.
"""

from __future__ import annotations

import ctypes
import time
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.kvcache.io_link import (
    ARENA_PAGE_BYTES,
    NativeIoDaemon,
    _crc32c_table,
    blake2b_16,
    crc32c,
    pack_superpage_footer,
    verify_superpage_footer,
)
from ayaka.utils.native_lib import load_native_kernels

if TYPE_CHECKING:
    from pathlib import Path


def _crc32c_ref(data: bytes | bytearray | memoryview, init_crc: int = 0) -> int:
    tbl = _crc32c_table()
    c = (~init_crc) & 0xFFFFFFFF
    for b in memoryview(data).cast("B"):
        c = tbl[(c ^ b) & 0xFF] ^ (c >> 8)
    return (~c) & 0xFFFFFFFF


@pytest.mark.unit
def test_crc32c_standard_vector_and_superpage_footer() -> None:
    # RFC 3720 / iSCSI standard Castagnoli CRC32C check value for b"123456789" == 0xE3069283
    assert crc32c(b"123456789") == 0xE3069283
    assert crc32c(b"") == 0

    # Verify 3-way parallel SSE4.2 path matches software reference bit-for-bit across sizes
    for n in (1, 7, 8, 63, 255, 767, 768, 769, 1536, 4096, 8192, 16385):
        buf = bytearray(((i * 131 + 17) & 0xFF) for i in range(n))
        expected = _crc32c_ref(buf, init_crc=0x12345678)
        assert crc32c(buf, init_crc=0x12345678) == expected
        assert crc32c(bytes(buf), init_crc=0x12345678) == expected
        assert crc32c(memoryview(buf), init_crc=0x12345678) == expected
        if n > 4:
            assert crc32c(buf, length=n - 4) == _crc32c_ref(buf[: n - 4])

    page = bytearray(8192)
    payload = bytes((i * 37) & 0xFF for i in range(6848))
    page[: len(payload)] = payload
    digest = blake2b_16(payload)
    pack_superpage_footer(page, payload_len=len(payload), digest16=digest, codec_ver=2, flags=0x24)

    res = verify_superpage_footer(page, verify_crc=True)
    assert res == (digest, len(payload), 2, 0x24)
    assert verify_superpage_footer(bytes(page), verify_crc=True) == res

    # Corrupt 1 bit in payload -> CRC32C detects immediately
    page[1234] ^= 0x01
    assert verify_superpage_footer(page, verify_crc=True) is None
    # Fast-path live mode (verify_crc=False) skips CRC32C check
    assert verify_superpage_footer(page, verify_crc=False) is not None


@pytest.mark.gpu
def test_native_io_daemon_cuda_graph_replays_and_coalesced_reads(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from ayaka.memory.pinned_ring import ZeroBouncePinnedRing

    if not torch.cuda.is_available() or load_native_kernels() is None:
        pytest.skip("CUDA or native library unavailable")

    slot_bytes = 8192  # Qwen3.5 K4V2 SuperPageV2
    num_slots = 32
    ring = ZeroBouncePinnedRing(num_slots=num_slots, slot_bytes=slot_bytes, register_cuda=True)
    daemon = NativeIoDaemon(
        tmp_path / "flashcore_v2.arena",
        total_bytes=4 * 1024 * 1024,
        num_layers=4,
        ring=ring,
        queue_depth=128,
    )
    try:
        assert daemon.doorbells_dev_ptr != 0
        assert daemon.cmds_dev_ptr != 0

        # 1. Write 4 contiguous 8 KiB SuperPages via LOW-priority lock-free SPSC bg ring
        ring_view = ring.buffer.view(num_slots, slot_bytes)
        expected_pages: list[bytes] = []
        for i in range(4):
            pat = bytes(((i + 1) * 17 + j) & 0xFF for j in range(slot_bytes))
            expected_pages.append(pat)
            ring_view[i].copy_(torch.frombuffer(bytearray(pat), dtype=torch.uint8))
            assert daemon.enqueue_bg_write(i * slot_bytes, i * slot_bytes, slot_bytes)
        assert daemon.drain_bg_writes(timeout_ms=5000)

        # 2. Populate cmd[0] directly (simulating GPU write): read 4 contiguous pages -> slots 8..11
        # Because arena_offsets [0, 8K, 16K, 24K] and slots [8, 9, 10, 11] are both contiguous,
        # NativeIoDaemon coalesces all 4 reads into 1 single 32 KiB SQE!
        cmd_ptr = daemon.cmds_host_ptr
        ctypes.c_uint32.from_address(cmd_ptr + 0).value = 4  # miss_count
        ctypes.c_uint32.from_address(cmd_ptr + 4).value = slot_bytes  # superpage_bytes
        for i in range(4):
            ctypes.c_uint64.from_address(cmd_ptr + 8 + i * 8).value = i * slot_bytes
            ctypes.c_uint32.from_address(cmd_ptr + 8 + 512 * 8 + i * 4).value = 8 + i

        # 3. Capture binary self-rearming handshake inside a CUDA Graph and replay 100 times!
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            # Warmup 2 runs
            for _ in range(2):
                daemon.wake()
                daemon.stream_signal_req(0, int(stream.cuda_stream))
                daemon.stream_wait_and_rearm(0, int(stream.cuda_stream))
            stream.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                daemon.stream_signal_req(0, int(stream.cuda_stream))
                daemon.stream_wait_and_rearm(0, int(stream.cuda_stream))

            daemon.wake()
            for _ in range(100):
                graph.replay()
            stream.synchronize()

        # Verify bit-exact DMA into ring slots 8..11
        for i in range(4):
            actual = bytes(ring_view[8 + i].numpy().tobytes())
            assert actual == expected_pages[i]

        st = daemon.stats()
        assert st.total_errors == 0
        assert st.total_requests >= 102
        # All 4 contiguous 8 KiB reads coalesced into 1 SQE per request!
        assert st.total_sqes_issued == st.total_requests

        # 4. Verify 0-miss fast-path inside a second CUDA Graph (1000 replays, 0 deadlock!)
        cmd1_ptr = daemon.cmds_host_ptr + (8 + 512 * 8 + 512 * 4)
        # Align stride of AyakaLayerReadCmd (64-byte aligned: 8 + 4096 + 2048 = 6152 -> 6208 B)
        cmd_stride = ((8 + 512 * 8 + 512 * 4 + 63) // 64) * 64
        cmd1_ptr = daemon.cmds_host_ptr + cmd_stride
        ctypes.c_uint32.from_address(cmd1_ptr + 0).value = 0  # miss_count = 0
        ctypes.c_uint32.from_address(cmd1_ptr + 4).value = ARENA_PAGE_BYTES

        with torch.cuda.stream(stream):
            daemon.wake()
            daemon.stream_signal_req(1, int(stream.cuda_stream))
            daemon.stream_wait_and_rearm(1, int(stream.cuda_stream))
            stream.synchronize()

            g0 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g0, stream=stream):
                daemon.stream_signal_req(1, int(stream.cuda_stream))
                daemon.stream_wait_and_rearm(1, int(stream.cuda_stream))

            daemon.wake()
            t0 = time.perf_counter()
            n_iters = 500
            for _ in range(n_iters):
                g0.replay()
            stream.synchronize()
            us_per_iter = (time.perf_counter() - t0) * 1e6 / n_iters
            assert us_per_iter < 200.0  # fast zero-miss handshake + graph launch

        st2 = daemon.stats()
        assert st2.zero_miss_fastpaths >= n_iters + 1
        assert st2.total_errors == 0

        # 5. Verify out-of-range arena_offset sets non-zero error_code & increments total_errors
        cmd2_ptr = daemon.cmd_host_ptr(2)
        ctypes.c_uint32.from_address(cmd2_ptr + 0).value = 1  # miss_count = 1
        ctypes.c_uint32.from_address(cmd2_ptr + 4).value = slot_bytes
        ctypes.c_uint64.from_address(cmd2_ptr + 8).value = (1 << 64) - 1  # invalid UINT64_MAX
        ctypes.c_uint32.from_address(cmd2_ptr + 8 + 512 * 8).value = 0
        with torch.cuda.stream(stream):
            daemon.wake()
            daemon.stream_signal_req(2, int(stream.cuda_stream))
            daemon.stream_wait_and_rearm(2, int(stream.cuda_stream))
            stream.synchronize()
        db2_err = ctypes.c_uint32.from_address(
            daemon.doorbells_host_ptr + 2 * NativeIoDaemon.DOORBELL_STRIDE_BYTES + 8
        ).value
        assert db2_err != 0
        assert daemon.stats().total_errors == 1
        assert daemon.bg_inflight() == 0
    finally:
        daemon.close()
        ring.close()


@pytest.mark.unit
def test_native_io_daemon_verify_crc_binding_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NativeIoDaemon forwards verify_crc to C ABI and refuses silent ignore on old libraries."""
    import ayaka.kvcache.io_link as io_link_mod

    class _FakeRing:
        host_ptr = 0x1000
        total_bytes = 65536
        slot_bytes = 8192

    calls: list[int] = []
    destroyed: list[int] = []

    class _FakeLib:
        def ayaka_io_daemon_create(
            self,
            _path: bytes,
            _total: ctypes.c_uint64,
            _qd: ctypes.c_uint32,
            _layers: ctypes.c_int32,
            _rptr: ctypes.c_void_p,
            _rbytes: ctypes.c_uint64,
            _rslot: ctypes.c_uint32,
            _pin: ctypes.c_int32,
            handle_out: Any,
        ) -> int:
            ctypes.cast(handle_out, ctypes.POINTER(ctypes.c_void_p))[0] = 0xCAFE
            return 0

        def ayaka_io_daemon_get_ptrs(
            self,
            _h: ctypes.c_void_p,
            _db_h: object,
            _db_d: object,
            _cmd_h: object,
            _cmd_d: object,
        ) -> int:
            return 0

        def ayaka_io_daemon_set_verify_crc(
            self, _h: ctypes.c_void_p, enabled: ctypes.c_int32
        ) -> int:
            calls.append(int(enabled.value))
            return 0

        def ayaka_io_daemon_destroy(self, _h: ctypes.c_void_p) -> int:
            destroyed.append(1)
            return 0

    monkeypatch.setattr(io_link_mod, "_bind_arena_io", lambda: _FakeLib())
    daemon = NativeIoDaemon(
        tmp_path / "fake.arena",
        total_bytes=65536,
        num_layers=2,
        ring=_FakeRing(),  # type: ignore[arg-type]
        verify_crc=True,
    )
    try:
        assert daemon.verify_crc is True
        assert calls == [1]
        daemon.set_verify_crc(False)
        assert daemon.verify_crc is False
        assert calls == [1, 0]
    finally:
        daemon.close()
    assert destroyed == [1]

    class _OldFakeLib(_FakeLib):
        ayaka_io_daemon_set_verify_crc = None  # type: ignore[assignment]

    monkeypatch.setattr(io_link_mod, "_bind_arena_io", lambda: _OldFakeLib())
    # Default verify_crc=False stays compatible with older native libraries.
    d_off = NativeIoDaemon(
        tmp_path / "old_off.arena",
        total_bytes=65536,
        num_layers=2,
        ring=_FakeRing(),  # type: ignore[arg-type]
        verify_crc=False,
    )
    try:
        assert d_off.verify_crc is False
    finally:
        d_off.close()

    # Enabling verify_crc=True on an older library must fail loudly and clean up its handle.
    destroyed.clear()
    with pytest.raises(RuntimeError, match="ayaka_io_daemon_set_verify_crc"):
        NativeIoDaemon(
            tmp_path / "old_on.arena",
            total_bytes=65536,
            num_layers=2,
            ring=_FakeRing(),  # type: ignore[arg-type]
            verify_crc=True,
        )
    assert destroyed == [1]


@pytest.mark.gpu
def test_native_io_daemon_live_read_verify_crc_detects_corruption(tmp_path: Path) -> None:
    """verify_crc=True catches 1-bit payload corruption on live daemon reads (-74 / -EBADMSG)."""
    torch = pytest.importorskip("torch")
    from ayaka.memory.pinned_ring import ZeroBouncePinnedRing

    if not torch.cuda.is_available() or load_native_kernels() is None:
        pytest.skip("CUDA or native library unavailable")

    slot_bytes = 8192
    num_slots = 8
    arena_path = tmp_path / "crc_live.arena"
    ring = ZeroBouncePinnedRing(num_slots=num_slots, slot_bytes=slot_bytes, register_cuda=True)
    daemon = NativeIoDaemon(
        arena_path,
        total_bytes=4 * 1024 * 1024,
        num_layers=2,
        ring=ring,
        queue_depth=64,
        verify_crc=True,
    )
    try:
        ring_view = ring.buffer.view(num_slots, slot_bytes)
        payload_len = 6848
        for idx in range(2):
            page = bytearray(slot_bytes)
            payload = bytes(((idx + 1) * 53 + j) & 0xFF for j in range(payload_len))
            page[:payload_len] = payload
            pack_superpage_footer(
                page,
                payload_len=payload_len,
                digest16=blake2b_16(payload),
                codec_ver=2,
                flags=0x24,
            )
            ring_view[idx].copy_(torch.frombuffer(page, dtype=torch.uint8))
            assert daemon.enqueue_bg_write(idx * slot_bytes, idx * slot_bytes, slot_bytes)
        assert daemon.drain_bg_writes(timeout_ms=5000)

        stream = torch.cuda.Stream()

        def read_page(arena_page_idx: int, dst_slot: int) -> int:
            cmd_ptr = daemon.cmd_host_ptr(0)
            ctypes.c_uint32.from_address(cmd_ptr + 0).value = 1
            ctypes.c_uint32.from_address(cmd_ptr + 4).value = slot_bytes
            ctypes.c_uint64.from_address(cmd_ptr + 8).value = arena_page_idx * slot_bytes
            ctypes.c_uint32.from_address(cmd_ptr + 8 + 512 * 8).value = dst_slot
            with torch.cuda.stream(stream):
                daemon.wake()
                daemon.stream_signal_req(0, int(stream.cuda_stream))
                daemon.stream_wait_and_rearm(0, int(stream.cuda_stream))
            stream.synchronize()
            raw_err = ctypes.c_uint32.from_address(daemon.doorbells_host_ptr + 8).value
            return ctypes.c_int32(raw_err).value

        # 1. Valid SuperPageV2 passes live CRC32C check with 0 errors.
        assert read_page(0, 4) == 0
        assert read_page(1, 5) == 0
        assert daemon.stats().total_errors == 0

        # 2. Flip 1 bit in page 0 on disk.
        with arena_path.open("r+b") as fh:
            fh.seek(1234)
            orig = fh.read(1)
            fh.seek(1234)
            fh.write(bytes([orig[0] ^ 0x01]))

        # 3. With verify_crc=False, live read skips CRC32C and reports 0 errors.
        daemon.set_verify_crc(False)
        assert read_page(0, 4) == 0
        assert daemon.stats().total_errors == 0

        # 4. With verify_crc=True, live read catches the 1-bit corruption (-EBADMSG = -74).
        daemon.set_verify_crc(True)
        assert read_page(0, 4) == -74
        assert daemon.stats().total_errors == 1

        # 5. Clean page 1 still reads cleanly with 0 additional errors.
        assert read_page(1, 5) == 0
        assert daemon.stats().total_errors == 1
    finally:
        daemon.close()
        ring.close()
