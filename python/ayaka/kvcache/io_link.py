"""UnifiedIoLink (3-Tier Pluggable Batch I/O) & Seal-Once BLAKE2b Immutable NVMe Arena Log.

Implements Breakthroughs 3 and 5 of Ayaka FlashCore:
- **UnifiedIoLink**: Single CUDA-Graph-safe ``IoBatch`` ABI spanning:
  - Tier A: Hopper SM90+ / MFlashKV GPUDirect NVMe/RoCE (plug-in hook)
  - Tier B (default consumer/workstation): Single pre-allocated 4 KiB-aligned Arena file +
    persistent batched Windows 11 ``IoRing`` / Linux ``O_DIRECT`` + Zero-Spin
    ``cuStreamWriteValue64`` / ``WaitValue64`` GPU<->Host doorbell + 4:1 WRR QoS
    (HIGH read prefetches ahead of LOW background Seal-Once writes).
  - Tier C: SealKV-over-RDMA / NIXL (using ``ayaka_sealkv_rdma_pack_blocks``).
- **ArenaSealLog (Breakthrough 5)**: Content-addressed 16-byte BLAKE2b immutable append-only
  NVMe Arena Log storing 4 KiB Super-Pages (64-80 SealKV tokens or LUT-3 tiles per page):
  - Global dedup across thousands of concurrent agent sessions (0 redundant writes).
  - Seal-Once immutability: only committed sealed blocks enter the log (0 dirty rollback).

Importing this module does not import torch.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import queue
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from ayaka.utils.math_utils import div_ceil
from ayaka.utils.native_lib import load_native_kernels
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.memory.pinned_ring import ZeroBouncePinnedRing

__all__ = [
    "ARENA_PAGE_BYTES",
    "IO_OP_READ",
    "IO_OP_WRITE",
    "IO_PRIO_HIGH",
    "IO_PRIO_LOW",
    "SUPERPAGE_FOOTER_BYTES",
    "SUPERPAGE_MAGIC",
    "ArenaSealLog",
    "ArenaSealStats",
    "IoBatchItem",
    "IoDaemonStats",
    "NativeIoDaemon",
    "StripedArenaSealLog",
    "UnifiedIoLink",
    "arena_io_backend_name",
    "blake2b_16",
    "coalesce_io_items",
    "crc32c",
    "pack_superpage_footer",
    "verify_superpage_footer",
]

#: Mandatory 4 KiB Super-Page alignment for NVMe Direct I/O and RDMA slabs.
ARENA_PAGE_BYTES: Final[int] = 4096
IO_OP_READ: Final[int] = 0
IO_OP_WRITE: Final[int] = 1
IO_PRIO_LOW: Final[int] = 0
IO_PRIO_HIGH: Final[int] = 1
SUPERPAGE_FOOTER_BYTES: Final[int] = 32
SUPERPAGE_MAGIC: Final[bytes] = b"AYSP"
_SP_FOOTER_FMT: Final[str] = (
    "<4sHH16sII"  # magic(4)+ver(2)+flags(2)+digest16(16)+plen(4)+crc32c(4)=32B
)

_LOG_MAGIC: Final[bytes] = b"AYAKASG1"
_LOG_HDR_FMT: Final[str] = "<8s16sII"  # magic(8) + blake2b16(16) + payload_len(4) + flags(4) = 32B
_LOG_HDR_SIZE: Final[int] = struct.calcsize(_LOG_HDR_FMT)


class _AyakaIoBatchDesc(ctypes.Structure):
    _fields_ = (
        ("arena_offset", ctypes.c_uint64),
        ("host_buf", ctypes.c_void_p),
        ("nbytes", ctypes.c_uint32),
        ("op", ctypes.c_uint8),
        ("prio", ctypes.c_uint8),
        ("flags", ctypes.c_uint16),
    )


def blake2b_16(data: bytes | memoryview) -> bytes:
    """Compute a 16-byte BLAKE2b content address for global prefix/page deduplication."""
    return hashlib.blake2b(data, digest_size=16).digest()


_crc32c_cache: tuple[int, ...] | None = None


def _crc32c_table() -> tuple[int, ...]:
    global _crc32c_cache
    if _crc32c_cache is None:
        tbl: list[int] = []
        for i in range(256):
            c = i
            for _ in range(8):
                c = (0x82F63B78 ^ (c >> 1)) if (c & 1) else (c >> 1)
            tbl.append(c)
        _crc32c_cache = tuple(tbl)
    return _crc32c_cache


def crc32c(
    data: bytes | bytearray | memoryview,
    init_crc: int = 0,
    *,
    length: int | None = None,
) -> int:
    """Castagnoli CRC32C using hardware SSE4.2/ARM64 C++ routine when available (zero-copy)."""
    lib = _bind_arena_io()
    mv = memoryview(data).cast("B")
    n = len(mv) if length is None else min(int(length), len(mv))
    if n <= 0:
        return init_crc & 0xFFFFFFFF
    if lib is not None and hasattr(lib, "ayaka_crc32c"):
        if isinstance(data, bytes):
            buf_ptr: object = ctypes.c_char_p(data)
            return int(lib.ayaka_crc32c(ctypes.c_uint32(init_crc), buf_ptr, ctypes.c_uint64(n)))
        if not mv.readonly and mv.c_contiguous:
            arr_t = ctypes.c_uint8 * n
            buf_addr = ctypes.addressof(arr_t.from_buffer(mv))
            return int(
                lib.ayaka_crc32c(
                    ctypes.c_uint32(init_crc), ctypes.c_void_p(buf_addr), ctypes.c_uint64(n)
                )
            )
        raw = mv[:n].tobytes()
        return int(
            lib.ayaka_crc32c(ctypes.c_uint32(init_crc), ctypes.c_char_p(raw), ctypes.c_uint64(n))
        )
    tbl = _crc32c_table()
    c = (~init_crc) & 0xFFFFFFFF
    for b in mv[:n]:
        c = tbl[(c ^ b) & 0xFF] ^ (c >> 8)
    return (~c) & 0xFFFFFFFF


def pack_superpage_footer(
    page_buf: bytearray | memoryview,
    *,
    payload_len: int,
    digest16: bytes,
    codec_ver: int = 1,
    flags: int = 0,
) -> None:
    """Stamp a 32-byte SuperPageV2 tail integrity footer + HW CRC32C at the end of ``page_buf``."""
    mv = memoryview(page_buf).cast("B")
    total = len(mv)
    if total < payload_len + SUPERPAGE_FOOTER_BYTES or (total % ARENA_PAGE_BYTES) != 0:
        raise ValueError(f"invalid superpage size {total} for payload_len={payload_len}")
    if len(digest16) < 16:
        raise ValueError("digest16 must be at least 16 bytes")
    footer_off = total - SUPERPAGE_FOOTER_BYTES
    # Pack header part [0..28) of the 32B footer first, then CRC32C over [0..total-4)
    struct.pack_into(
        _SP_FOOTER_FMT,
        mv,
        footer_off,
        SUPERPAGE_MAGIC,
        codec_ver,
        flags,
        digest16[:16],
        payload_len,
        0,
    )
    chk = crc32c(mv, length=total - 4)
    struct.pack_into("<I", mv, total - 4, chk)


def verify_superpage_footer(
    page_buf: bytes | bytearray | memoryview,
    *,
    verify_crc: bool = True,
) -> tuple[bytes, int, int, int] | None:
    """Validate a SuperPageV2 tail footer; return ``(digest16, payload_len, codec_ver, flags)``."""
    mv = memoryview(page_buf).cast("B")
    total = len(mv)
    if total < SUPERPAGE_FOOTER_BYTES:
        return None
    magic, codec_ver, flags, digest16, payload_len, stored_crc = struct.unpack_from(
        _SP_FOOTER_FMT, mv, total - SUPERPAGE_FOOTER_BYTES
    )
    if magic != SUPERPAGE_MAGIC or payload_len > total - SUPERPAGE_FOOTER_BYTES:
        return None
    if verify_crc and crc32c(page_buf, length=total - 4) != stored_crc:
        return None
    return digest16, payload_len, codec_ver, flags


class _AyakaIoDaemonStatsC(ctypes.Structure):
    _fields_ = (
        ("total_requests", ctypes.c_uint64),
        ("zero_miss_fastpaths", ctypes.c_uint64),
        ("total_pages_read", ctypes.c_uint64),
        ("total_sqes_issued", ctypes.c_uint64),
        ("total_bg_writes", ctypes.c_uint64),
        ("total_errors", ctypes.c_uint64),
    )


@dataclass(frozen=True, slots=True)
class IoDaemonStats:
    """Live telemetry from the C++ :class:`NativeIoDaemon` thread."""

    total_requests: int
    zero_miss_fastpaths: int
    total_pages_read: int
    total_sqes_issued: int
    total_bg_writes: int
    total_errors: int


def _bind_arena_io() -> ctypes.CDLL | None:
    lib = load_native_kernels()
    if lib is None or not hasattr(lib, "ayaka_arena_open"):
        return None
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    lib.ayaka_arena_io_backend_name.argtypes = []
    lib.ayaka_arena_io_backend_name.restype = ctypes.c_char_p
    lib.ayaka_arena_open.argtypes = [ctypes.c_char_p, u64, u32, ctypes.POINTER(vp)]
    lib.ayaka_arena_open.restype = i32
    lib.ayaka_arena_close.argtypes = [vp]
    lib.ayaka_arena_close.restype = i32
    lib.ayaka_arena_submit_batch.argtypes = [vp, ctypes.POINTER(_AyakaIoBatchDesc), u32]
    lib.ayaka_arena_submit_batch.restype = i32
    if hasattr(lib, "ayaka_arena_register_buffer"):
        lib.ayaka_arena_register_buffer.argtypes = [vp, vp, u64]
        lib.ayaka_arena_register_buffer.restype = i32
    if hasattr(lib, "ayaka_doorbell_alloc"):
        lib.ayaka_doorbell_alloc.argtypes = [
            ctypes.POINTER(vp),
            ctypes.POINTER(ctypes.POINTER(u64)),
        ]
        lib.ayaka_doorbell_alloc.restype = i32
        lib.ayaka_doorbell_free.argtypes = [vp]
        lib.ayaka_doorbell_free.restype = i32
        lib.ayaka_doorbell_stream_signal.argtypes = [vp, i32, u64, vp]
        lib.ayaka_doorbell_stream_signal.restype = i32
        lib.ayaka_doorbell_stream_wait.argtypes = [vp, i32, u64, vp]
        lib.ayaka_doorbell_stream_wait.restype = i32
    if hasattr(lib, "ayaka_crc32c"):
        lib.ayaka_crc32c.argtypes = [u32, vp, u64]
        lib.ayaka_crc32c.restype = u32
    if hasattr(lib, "ayaka_io_daemon_create"):
        lib.ayaka_io_daemon_create.argtypes = [
            ctypes.c_char_p,
            u64,
            u32,
            i32,
            vp,
            u64,
            u32,
            i32,
            ctypes.POINTER(vp),
        ]
        lib.ayaka_io_daemon_create.restype = i32
        lib.ayaka_io_daemon_destroy.argtypes = [vp]
        lib.ayaka_io_daemon_destroy.restype = i32
        lib.ayaka_io_daemon_wake.argtypes = [vp]
        lib.ayaka_io_daemon_wake.restype = i32
        if hasattr(lib, "ayaka_io_daemon_set_verify_crc"):
            lib.ayaka_io_daemon_set_verify_crc.argtypes = [vp, i32]
            lib.ayaka_io_daemon_set_verify_crc.restype = i32
        lib.ayaka_io_daemon_get_ptrs.argtypes = [
            vp,
            ctypes.POINTER(vp),
            ctypes.POINTER(u64),
            ctypes.POINTER(vp),
            ctypes.POINTER(u64),
        ]
        lib.ayaka_io_daemon_get_ptrs.restype = i32
        lib.ayaka_io_daemon_enqueue_bg_write.argtypes = [vp, u64, u64, u32]
        lib.ayaka_io_daemon_enqueue_bg_write.restype = i32
        lib.ayaka_io_daemon_drain_bg_writes.argtypes = [vp, u32]
        lib.ayaka_io_daemon_drain_bg_writes.restype = i32
        if hasattr(lib, "ayaka_io_daemon_bg_inflight"):
            lib.ayaka_io_daemon_bg_inflight.argtypes = [vp]
            lib.ayaka_io_daemon_bg_inflight.restype = u32
        lib.ayaka_io_daemon_stats.argtypes = [vp, ctypes.POINTER(_AyakaIoDaemonStatsC)]
        lib.ayaka_io_daemon_stats.restype = i32
        lib.ayaka_io_daemon_backend_name.argtypes = [vp]
        lib.ayaka_io_daemon_backend_name.restype = ctypes.c_char_p
    if hasattr(lib, "ayaka_doorbell_stream_write32_ptr"):
        lib.ayaka_doorbell_stream_write32_ptr.argtypes = [u64, u32, vp]
        lib.ayaka_doorbell_stream_write32_ptr.restype = i32
        lib.ayaka_doorbell_stream_wait_eq32_ptr.argtypes = [u64, u32, vp]
        lib.ayaka_doorbell_stream_wait_eq32_ptr.restype = i32
    return lib


def arena_io_backend_name() -> str:
    """Return the active UnifiedIoLink Tier B native backend name."""
    lib = _bind_arena_io()
    if lib is not None:
        raw = lib.ayaka_arena_io_backend_name()
        if raw:
            return raw.decode("ascii", errors="replace")
    return "python_arena_fallback"


@dataclass(frozen=True, slots=True)
class IoBatchItem:
    """One 4 KiB-aligned page transfer descriptor inside a UnifiedIoLink batch."""

    arena_offset: int
    host_ptr: int
    nbytes: int
    op: int = IO_OP_READ
    prio: int = IO_PRIO_HIGH


def coalesce_io_items(
    items: Sequence[IoBatchItem],
    *,
    max_bytes: int = 65536,
) -> list[IoBatchItem]:
    """Merge adjacent items with contiguous Arena offsets and contiguous host buffers.

    Reduces NVMe SQE submission count by up to 16x (4 KiB -> 64 KiB transfers) while
    preserving WRR priority separation and exact byte boundaries.
    """
    if len(items) <= 1:
        return list(items)
    merged: list[IoBatchItem] = []
    cur = items[0]
    for nxt in items[1:]:
        if (
            nxt.op == cur.op
            and nxt.prio == cur.prio
            and nxt.arena_offset == cur.arena_offset + cur.nbytes
            and nxt.host_ptr == cur.host_ptr + cur.nbytes
            and cur.nbytes + nxt.nbytes <= max_bytes
        ):
            cur = IoBatchItem(
                arena_offset=cur.arena_offset,
                host_ptr=cur.host_ptr,
                nbytes=cur.nbytes + nxt.nbytes,
                op=cur.op,
                prio=cur.prio,
            )
        else:
            merged.append(cur)
            cur = nxt
    merged.append(cur)
    return merged


@dataclass(slots=True)
class _AsyncBatchFuture:
    done: threading.Event
    error: BaseException | None = None


class UnifiedIoLink:
    """CUDA-Graph-safe batched Arena I/O transport with WRR QoS and Zero-Spin Doorbell."""

    def __init__(
        self,
        arena_path: Path | str,
        *,
        total_bytes: int,
        queue_depth: int = 256,
        enable_doorbell: bool = False,
    ) -> None:
        require_int(total_bytes, "total_bytes", minimum=ARENA_PAGE_BYTES)
        require_int(queue_depth, "queue_depth", minimum=16)
        self.arena_path = Path(arena_path)
        self.arena_path.parent.mkdir(parents=True, exist_ok=True)
        self.total_bytes = div_ceil(total_bytes, ARENA_PAGE_BYTES) * ARENA_PAGE_BYTES
        self.queue_depth = queue_depth
        self._lib: ctypes.CDLL | None = _bind_arena_io()
        self._handle: ctypes.c_void_p | None = None
        self._fallback_fd: int | None = None
        self._doorbell: ctypes.c_void_p | None = None
        self._doorbell_host: Any = None
        self._doorbell_seq: int = 0

        if self._lib is not None:
            handle = ctypes.c_void_p()
            rc = int(
                self._lib.ayaka_arena_open(
                    os.fsencode(self.arena_path),
                    ctypes.c_uint64(self.total_bytes),
                    ctypes.c_uint32(queue_depth),
                    ctypes.byref(handle),
                )
            )
            if rc == 0 and handle.value:
                self._handle = handle
                self._backend = arena_io_backend_name()
            else:
                self._open_python_fallback()
        else:
            self._open_python_fallback()

        if enable_doorbell and self._lib is not None and hasattr(self._lib, "ayaka_doorbell_alloc"):
            db = ctypes.c_void_p()
            hp = ctypes.POINTER(ctypes.c_uint64)()
            if int(self._lib.ayaka_doorbell_alloc(ctypes.byref(db), ctypes.byref(hp))) == 0:
                self._doorbell = db
                self._doorbell_host = hp

        # WRR QoS background queues: HIGH (read prefetch) drained 4:1 over LOW (bg writes)
        self._high_q: queue.Queue[tuple[tuple[IoBatchItem, ...], _AsyncBatchFuture] | None] = (
            queue.Queue()
        )
        self._low_q: queue.Queue[tuple[tuple[IoBatchItem, ...], _AsyncBatchFuture] | None] = (
            queue.Queue()
        )
        self._wake = threading.Event()
        self._closed = False
        self._worker = threading.Thread(
            target=self._worker_loop, name="ayaka-unified-iolink", daemon=True
        )
        self._worker.start()

    def _open_python_fallback(self) -> None:
        self._backend = "python_arena_fallback"
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
        fd = os.open(self.arena_path, flags, 0o644)
        st = os.fstat(fd)
        if st.st_size < self.total_bytes:
            os.ftruncate(fd, self.total_bytes)
        self._fallback_fd = fd

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def has_doorbell(self) -> bool:
        return self._doorbell is not None

    def register_pinned_ring(self, ring: ZeroBouncePinnedRing) -> bool:
        """Pre-register a HugePage pinned ring slab with Win11 IoRing / Linux io_uring.

        Eliminates per-SQE kernel MDL lock/unlock overhead on Direct I/O submissions.
        Returns True if kernel buffer registration succeeded.
        """
        if (
            self._handle is None
            or self._lib is None
            or not hasattr(self._lib, "ayaka_arena_register_buffer")
        ):
            return False
        rc = int(
            self._lib.ayaka_arena_register_buffer(
                self._handle,
                ctypes.c_void_p(ring.host_ptr),
                ctypes.c_uint64(ring.total_bytes),
            )
        )
        return rc == 0

    def submit_batch_sync(self, items: Sequence[IoBatchItem], *, coalesce: bool = True) -> None:
        """Execute a batch of 4 KiB-aligned Arena reads/writes synchronously via native IoRing."""
        if not items:
            return
        work = coalesce_io_items(items) if coalesce and len(items) > 1 else items
        if self._handle is not None and self._lib is not None:
            n = len(work)
            arr = (_AyakaIoBatchDesc * n)()
            for i, it in enumerate(work):
                arr[i].arena_offset = it.arena_offset
                arr[i].host_buf = it.host_ptr
                arr[i].nbytes = it.nbytes
                arr[i].op = it.op
                arr[i].prio = it.prio
                arr[i].flags = 0
            rc = int(self._lib.ayaka_arena_submit_batch(self._handle, arr, n))
            if rc != 0:
                raise OSError(f"ayaka_arena_submit_batch failed with status {rc}")
            return

        if self._fallback_fd is None:
            raise RuntimeError("UnifiedIoLink is closed")
        ordered = [it for it in work if it.prio == IO_PRIO_HIGH] + [
            it for it in work if it.prio != IO_PRIO_HIGH
        ]
        for it in ordered:
            os.lseek(self._fallback_fd, it.arena_offset, os.SEEK_SET)
            buf_type = ctypes.c_char * it.nbytes
            buf = buf_type.from_address(it.host_ptr)
            if it.op == IO_OP_READ:
                data = os.read(self._fallback_fd, it.nbytes)
                ctypes.memmove(it.host_ptr, data, len(data))
            else:
                os.write(self._fallback_fd, bytes(buf))

    def submit_async(
        self, items: Sequence[IoBatchItem], *, prio: int = IO_PRIO_HIGH
    ) -> _AsyncBatchFuture:
        """Enqueue a batch onto the WRR QoS worker thread (HIGH=reads, LOW=bg writes)."""
        fut = _AsyncBatchFuture(done=threading.Event())
        if not items:
            fut.done.set()
            return fut
        q = self._high_q if prio == IO_PRIO_HIGH else self._low_q
        q.put((tuple(items), fut))
        self._wake.set()
        return fut

    def wait(self, fut: _AsyncBatchFuture) -> None:
        """Wait for an asynchronous I/O batch future to finish."""
        fut.done.wait()
        if fut.error is not None:
            raise fut.error

    def stream_wait_doorbell(self, stream_ptr: int, target_seq: int) -> None:
        """Insert a zero-spin ``cuStreamWaitValue64`` barrier into ``stream_ptr``."""
        if self._doorbell is not None and self._lib is not None:
            rc = int(
                self._lib.ayaka_doorbell_stream_wait(
                    self._doorbell, 0, ctypes.c_uint64(target_seq), ctypes.c_void_p(stream_ptr)
                )
            )
            if rc != 0:
                raise RuntimeError(f"ayaka_doorbell_stream_wait failed with status {rc}")

    def host_signal_doorbell(self, seq: int) -> None:
        """Write ``seq`` from host CPU to release GPU streams waiting on the doorbell."""
        if self._doorbell_host is not None:
            self._doorbell_host[0] = seq

    def _worker_loop(self) -> None:
        from ayaka.device.numa import physical_core_count, pin_current_thread

        # Pin the dedicated NVMe I/O poller thread to the last physical core to minimize jitter.
        with contextlib.suppress(Exception):
            pin_current_thread(max(0, physical_core_count() - 1))
        high_streak = 0
        while not self._closed:
            job = None
            try:
                if high_streak < 4 and not self._high_q.empty():
                    job = self._high_q.get_nowait()
                    high_streak += 1
                elif not self._low_q.empty():
                    job = self._low_q.get_nowait()
                    high_streak = 0
                elif not self._high_q.empty():
                    job = self._high_q.get_nowait()
                    high_streak += 1
            except queue.Empty:
                job = None
            if job is None:
                self._wake.wait(timeout=0.01)
                self._wake.clear()
                continue
            items, fut = job
            try:
                self.submit_batch_sync(items)
            except BaseException as exc:
                fut.error = exc
            finally:
                fut.done.set()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._wake.set()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
        if self._doorbell is not None and self._lib is not None:
            self._lib.ayaka_doorbell_free(self._doorbell)
            self._doorbell = None
            self._doorbell_host = None
        if self._handle is not None and self._lib is not None:
            self._lib.ayaka_arena_close(self._handle)
            self._handle = None
        if self._fallback_fd is not None:
            os.close(self._fallback_fd)
            self._fallback_fd = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


@dataclass(frozen=True, slots=True)
class ArenaSealStats:
    """Telemetry for :class:`ArenaSealLog`."""

    backend: str
    total_pages: int
    used_pages: int
    unique_entries: int
    dedup_hits: int
    read_hits: int
    read_misses: int
    bytes_written: int
    bytes_saved_by_dedup: int


def _alloc_aligned(nbytes: int) -> tuple[bytearray, int, int]:
    raw = bytearray(nbytes + ARENA_PAGE_BYTES)
    base = ctypes.addressof(ctypes.c_char.from_buffer(raw))
    rem = base % ARENA_PAGE_BYTES
    off = 0 if rem == 0 else (ARENA_PAGE_BYTES - rem)
    return raw, off, base + off


class ArenaSealLog:
    """Breakthrough 5: Seal-Once Content-Addressed Immutable 16-byte BLAKE2b NVMe Arena Log.

    - Stores 4 KiB-aligned Super-Pages inside ONE pre-allocated Arena file via
      :class:`UnifiedIoLink`.
    - Deduplicates globally across all agent sessions by 16-byte BLAKE2b content digest.
    - Append-only circular ring log: zero SSD fragmentation, zero dirty rollback on rejected drafts.
    """

    def __init__(
        self,
        root: Path | str,
        *,
        max_bytes: int = 256 * 1024 * 1024,
        queue_depth: int = 256,
        enable_doorbell: bool = False,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.arena_file = self.root / "ayaka_flashcore_arena.bin"
        self._link = UnifiedIoLink(
            self.arena_file,
            total_bytes=max_bytes,
            queue_depth=queue_depth,
            enable_doorbell=enable_doorbell,
        )
        self._doorbell_seq = 0
        self._total_pages = self._link.total_bytes // ARENA_PAGE_BYTES
        self._cursor_page = 0
        # digest16 -> (start_page, num_pages, payload_len)
        self._index: dict[bytes, tuple[int, int, int]] = {}
        # start_page -> digest16 (for circular ring eviction)
        self._page_owner: dict[int, bytes] = {}
        self._dedup_hits = 0
        self._read_hits = 0
        self._read_misses = 0
        self._bytes_written = 0
        self._bytes_saved = 0
        self._lock = threading.Lock()

    @property
    def backend(self) -> str:
        return self._link.backend

    @property
    def io_link(self) -> UnifiedIoLink:
        return self._link

    def register_pinned_ring(self, ring: ZeroBouncePinnedRing) -> bool:
        """Register ``ring`` with the underlying IoRing/io_uring handle for zero-bounce DMA."""
        return self._link.register_pinned_ring(ring)

    def read_batch_into_pinned_ring(
        self,
        digests: Sequence[bytes],
        ring: ZeroBouncePinnedRing,
        *,
        start_slot: int = 0,
        signal_doorbell: bool = False,
    ) -> tuple[list[tuple[int, int, int] | None], int]:
        """Batch-read content-addressed pages directly into ``ring`` slots (0 bounce memcpy).

        Returns ``(slots_info, doorbell_seq)`` where each entry is
        ``(slot_index, payload_offset_in_slot, payload_len)`` or ``None`` on miss.
        """
        results: list[tuple[int, int, int] | None] = [None] * len(digests)
        staged: list[tuple[int, bytes, int, int]] = []
        items: list[IoBatchItem] = []
        slot_cursor = start_slot

        with self._lock:
            for idx, digest in enumerate(digests):
                key = digest[:16]
                entry = self._index.get(key)
                if entry is None:
                    self._read_misses += 1
                    continue
                if slot_cursor >= ring.num_slots:
                    break
                start_page, num_pages, _plen = entry
                nbytes = num_pages * ARENA_PAGE_BYTES
                if nbytes > ring.slot_bytes:
                    raise ValueError(
                        f"Arena entry ({nbytes} B) exceeds pinned ring slot_bytes "
                        f"({ring.slot_bytes} B)"
                    )
                self._read_hits += 1
                slot_idx = slot_cursor
                slot_cursor += 1
                slot_ptr = ring.slot_host_ptr(slot_idx)
                staged.append((idx, key, slot_idx, slot_ptr))
                items.append(
                    IoBatchItem(
                        arena_offset=start_page * ARENA_PAGE_BYTES,
                        host_ptr=slot_ptr,
                        nbytes=nbytes,
                        op=IO_OP_READ,
                        prio=IO_PRIO_HIGH,
                    )
                )

        if items:
            self._link.submit_batch_sync(items, coalesce=False)
            for idx, key, slot_idx, slot_ptr in staged:
                hdr_bytes = ctypes.string_at(slot_ptr, _LOG_HDR_SIZE)
                magic, stored_key, plen, _flags = struct.unpack(_LOG_HDR_FMT, hdr_bytes)
                if magic == _LOG_MAGIC and stored_key == key:
                    results[idx] = (slot_idx, _LOG_HDR_SIZE, plen)

        seq = 0
        if signal_doorbell and self._link.has_doorbell:
            self._doorbell_seq += 1
            seq = self._doorbell_seq
            self._link.host_signal_doorbell(seq)
        return results, seq

    def stats(self) -> ArenaSealStats:
        with self._lock:
            used_pages = sum(npages for _, npages, _ in self._index.values())
            return ArenaSealStats(
                backend=self._link.backend,
                total_pages=self._total_pages,
                used_pages=used_pages,
                unique_entries=len(self._index),
                dedup_hits=self._dedup_hits,
                read_hits=self._read_hits,
                read_misses=self._read_misses,
                bytes_written=self._bytes_written,
                bytes_saved_by_dedup=self._bytes_saved,
            )

    def _reserve_pages_locked(self, num_pages: int) -> int:
        if num_pages > self._total_pages:
            raise ValueError(
                f"entry requires {num_pages} pages, exceeding Arena capacity {self._total_pages}"
            )
        if self._cursor_page + num_pages > self._total_pages:
            self._cursor_page = 0
        start = self._cursor_page
        # Evict any entries occupying [start, start + num_pages)
        for p in range(start, start + num_pages):
            old_digest = self._page_owner.pop(p, None)
            if old_digest is not None:
                old_entry = self._index.pop(old_digest, None)
                if old_entry is not None:
                    old_start, old_npages, _ = old_entry
                    for op in range(old_start, old_start + old_npages):
                        self._page_owner.pop(op, None)
        self._cursor_page = (start + num_pages) % self._total_pages
        return start

    def put_seal_once(
        self,
        payload: bytes | memoryview,
        *,
        digest: bytes | None = None,
        async_write: bool = False,
    ) -> tuple[bytes, bool]:
        """Seal-Once immutable write with 16-byte BLAKE2b global deduplication.

        Returns ``(digest16, wrote_new)``. If an identical content digest already resides in
        the Arena (e.g. shared system prompt across 1,000 agent sessions), returns immediately
        with ``wrote_new=False`` and 0 bytes written to NVMe.
        """
        raw_bytes = bytes(payload)
        key = digest[:16] if digest is not None else blake2b_16(raw_bytes)
        framed_len = _LOG_HDR_SIZE + len(raw_bytes)
        aligned_len = div_ceil(framed_len, ARENA_PAGE_BYTES) * ARENA_PAGE_BYTES
        num_pages = aligned_len // ARENA_PAGE_BYTES

        with self._lock:
            if key in self._index:
                self._dedup_hits += 1
                self._bytes_saved += aligned_len
                return key, False
            start_page = self._reserve_pages_locked(num_pages)

        buf, off, addr = _alloc_aligned(aligned_len)
        hdr = struct.pack(_LOG_HDR_FMT, _LOG_MAGIC, key, len(raw_bytes), 0)
        buf[off : off + _LOG_HDR_SIZE] = hdr
        buf[off + _LOG_HDR_SIZE : off + _LOG_HDR_SIZE + len(raw_bytes)] = raw_bytes
        item = IoBatchItem(
            arena_offset=start_page * ARENA_PAGE_BYTES,
            host_ptr=addr,
            nbytes=aligned_len,
            op=IO_OP_WRITE,
            prio=IO_PRIO_LOW,
        )
        if async_write:
            fut = self._link.submit_async((item,), prio=IO_PRIO_LOW)
            self._link.wait(fut)
        else:
            self._link.submit_batch_sync((item,))

        with self._lock:
            self._index[key] = (start_page, num_pages, len(raw_bytes))
            for p in range(start_page, start_page + num_pages):
                self._page_owner[p] = key
            self._bytes_written += aligned_len
        return key, True

    def get_batch(self, digests: Sequence[bytes]) -> list[bytes | None]:
        """Read a batch of content-addressed Super-Pages in ONE HIGH-priority IoRing batch."""
        n = len(digests)
        results: list[bytes | None] = [None] * n
        staged: list[tuple[int, bytes, bytearray, int, int, int]] = []
        items: list[IoBatchItem] = []

        with self._lock:
            for idx, d in enumerate(digests):
                key = d[:16]
                entry = self._index.get(key)
                if entry is None:
                    self._read_misses += 1
                    continue
                self._read_hits += 1
                start_page, num_pages, payload_len = entry
                nbytes = num_pages * ARENA_PAGE_BYTES
                buf, off, addr = _alloc_aligned(nbytes)
                staged.append((idx, key, buf, off, nbytes, payload_len))
                items.append(
                    IoBatchItem(
                        arena_offset=start_page * ARENA_PAGE_BYTES,
                        host_ptr=addr,
                        nbytes=nbytes,
                        op=IO_OP_READ,
                        prio=IO_PRIO_HIGH,
                    )
                )

        if items:
            self._link.submit_batch_sync(items)
            for idx, key, buf, off, _nbytes, _plen in staged:
                magic, stored_key, plen, _flags = struct.unpack(
                    _LOG_HDR_FMT, buf[off : off + _LOG_HDR_SIZE]
                )
                if magic == _LOG_MAGIC and stored_key == key:
                    results[idx] = bytes(buf[off + _LOG_HDR_SIZE : off + _LOG_HDR_SIZE + plen])
        return results

    def contains(self, digest: bytes) -> bool:
        with self._lock:
            return digest[:16] in self._index

    def read_into_pinned_slot(
        self,
        digest: bytes,
        ring: ZeroBouncePinnedRing,
        slot_index: int,
    ) -> tuple[int, int] | None:
        """Zero-bounce NVMe -> HugePage Pinned Ring read (ready for GPU UVA SMEM attention).

        Returns ``(payload_offset_in_slot, payload_len)`` if found, else ``None``.
        """
        key = digest[:16]
        with self._lock:
            entry = self._index.get(key)
            if entry is None:
                self._read_misses += 1
                return None
            self._read_hits += 1
            start_page, num_pages, _plen = entry
        nbytes = num_pages * ARENA_PAGE_BYTES
        if nbytes > ring.slot_bytes:
            raise ValueError(
                f"Arena entry ({nbytes} B) exceeds pinned ring slot_bytes ({ring.slot_bytes} B)"
            )
        slot_ptr = ring.slot_host_ptr(slot_index)
        item = IoBatchItem(
            arena_offset=start_page * ARENA_PAGE_BYTES,
            host_ptr=slot_ptr,
            nbytes=nbytes,
            op=IO_OP_READ,
            prio=IO_PRIO_HIGH,
        )
        self._link.submit_batch_sync((item,), coalesce=False)
        hdr_bytes = ctypes.string_at(slot_ptr, _LOG_HDR_SIZE)
        magic, stored_key, plen, _flags = struct.unpack(_LOG_HDR_FMT, hdr_bytes)
        if magic != _LOG_MAGIC or stored_key != key:
            return None
        return _LOG_HDR_SIZE, plen

    def close(self) -> None:
        self._link.close()


class StripedArenaSealLog:
    """Software-RAID multi-NVMe striped :class:`ArenaSealLog`.

    Shards content-addressed 16-byte BLAKE2b Super-Pages across ``N`` NVMe mount points
    by ``digest[0] % N``, linearly scaling aggregate NVMe bandwidth across multiple drives
    without requiring OS RAID0 configuration.
    """

    def __init__(
        self,
        roots: Sequence[Path | str],
        *,
        max_bytes_per_drive: int = 256 * 1024 * 1024,
        queue_depth: int = 256,
    ) -> None:
        if not roots:
            raise ValueError("roots must contain at least one directory")
        self._shards: tuple[ArenaSealLog, ...] = tuple(
            ArenaSealLog(r, max_bytes=max_bytes_per_drive, queue_depth=queue_depth) for r in roots
        )

    @property
    def num_shards(self) -> int:
        return len(self._shards)

    def _shard_for(self, digest: bytes) -> ArenaSealLog:
        return self._shards[digest[0] % len(self._shards)]

    def put_seal_once(
        self,
        payload: bytes | memoryview,
        *,
        digest: bytes | None = None,
        async_write: bool = False,
    ) -> tuple[bytes, bool]:
        raw_bytes = bytes(payload)
        key = digest[:16] if digest is not None else blake2b_16(raw_bytes)
        return self._shard_for(key).put_seal_once(raw_bytes, digest=key, async_write=async_write)

    def get_batch(self, digests: Sequence[bytes]) -> list[bytes | None]:
        n = len(digests)
        results: list[bytes | None] = [None] * n
        by_shard: dict[int, list[tuple[int, bytes]]] = {}
        for idx, d in enumerate(digests):
            key = d[:16]
            sid = key[0] % len(self._shards)
            by_shard.setdefault(sid, []).append((idx, key))
        for sid, pairs in by_shard.items():
            sub_res = self._shards[sid].get_batch([k for _, k in pairs])
            for (orig_idx, _), val in zip(pairs, sub_res, strict=True):
                results[orig_idx] = val
        return results

    def contains(self, digest: bytes) -> bool:
        key = digest[:16]
        return self._shard_for(key).contains(key)

    def close(self) -> None:
        for s in self._shards:
            s.close()


class NativeIoDaemon:
    """FlashCore v2 pure C++ NVMe I/O daemon with self-rearming CUDA Graph doorbells.

    Eliminates Python, GIL, ``ctypes`` per-batch allocations, and CPU ``memcpy`` from the decode
    hot path. GPU kernels write miss descriptors into fixed UVA ``AyakaLayerReadCmd[L]`` and flip
    ``req_flag[L] = 1``; the pinned C++ thread coalesces contiguous reads (<= 64 KiB) directly into
    ``ZeroBouncePinnedRing`` via ``IoRing v3`` / ``io_uring FIXED`` and flips ``done_flag[L] = 1``.
    """

    #: Stride in bytes of one ``AyakaLayerDoorbell`` cacheline struct.
    DOORBELL_STRIDE_BYTES: Final[int] = 64
    #: Stride in bytes of one ``AyakaLayerReadCmd`` struct (64B-aligned).
    CMD_STRIDE_BYTES: Final[int] = 6208
    #: Byte offset of ``req_flag`` inside ``AyakaLayerDoorbell``.
    REQ_FLAG_OFFSET: Final[int] = 0
    #: Byte offset of ``done_flag`` inside ``AyakaLayerDoorbell``.
    DONE_FLAG_OFFSET: Final[int] = 4
    #: Byte offset of ``error_code`` inside ``AyakaLayerDoorbell``.
    ERROR_CODE_OFFSET: Final[int] = 8

    def __init__(
        self,
        arena_path: Path | str,
        *,
        total_bytes: int,
        num_layers: int,
        ring: ZeroBouncePinnedRing,
        queue_depth: int = 256,
        pin_core: int = -1,
        verify_crc: bool = False,
    ) -> None:
        require_int(total_bytes, "total_bytes", minimum=ARENA_PAGE_BYTES)
        require_int(num_layers, "num_layers", minimum=1)
        lib = _bind_arena_io()
        if lib is None or not hasattr(lib, "ayaka_io_daemon_create"):
            raise RuntimeError("native ayaka_io_daemon_create is unavailable")
        self.arena_path = Path(arena_path)
        self.arena_path.parent.mkdir(parents=True, exist_ok=True)
        self.total_bytes = div_ceil(total_bytes, ARENA_PAGE_BYTES) * ARENA_PAGE_BYTES
        self.num_layers = num_layers
        self._ring = ring
        self._lib = lib
        handle = ctypes.c_void_p()
        rc = int(
            lib.ayaka_io_daemon_create(
                os.fsencode(self.arena_path),
                ctypes.c_uint64(self.total_bytes),
                ctypes.c_uint32(queue_depth),
                ctypes.c_int32(num_layers),
                ctypes.c_void_p(ring.host_ptr),
                ctypes.c_uint64(ring.total_bytes),
                ctypes.c_uint32(ring.slot_bytes),
                ctypes.c_int32(pin_core),
                ctypes.byref(handle),
            )
        )
        if rc != 0 or not handle.value:
            raise OSError(f"ayaka_io_daemon_create failed with status {rc}")
        self._handle: ctypes.c_void_p | None = handle
        db_h = ctypes.c_void_p()
        db_d = ctypes.c_uint64(0)
        cmd_h = ctypes.c_void_p()
        cmd_d = ctypes.c_uint64(0)
        lib.ayaka_io_daemon_get_ptrs(
            handle,
            ctypes.byref(db_h),
            ctypes.byref(db_d),
            ctypes.byref(cmd_h),
            ctypes.byref(cmd_d),
        )
        self.doorbells_host_ptr: int = int(db_h.value or 0)
        self.doorbells_dev_ptr: int = int(db_d.value)
        self.cmds_host_ptr: int = int(cmd_h.value or 0)
        self.cmds_dev_ptr: int = int(cmd_d.value)
        self._verify_crc: bool = False
        try:
            self.set_verify_crc(bool(verify_crc))
        except BaseException:
            self.close()
            raise

    @property
    def verify_crc(self) -> bool:
        """Whether live reads verify SuperPageV2 footers with hardware CRC32C."""
        return self._verify_crc

    def set_verify_crc(self, enabled: bool) -> None:
        """Enable or disable live-read SuperPageV2 footer + CRC32C verification."""
        flag = bool(enabled)
        if self._handle is None:
            raise RuntimeError("NativeIoDaemon is closed")
        setter = getattr(self._lib, "ayaka_io_daemon_set_verify_crc", None)
        if setter is None:
            if flag:
                raise RuntimeError(
                    "loaded native library lacks ayaka_io_daemon_set_verify_crc; rebuild csrc/"
                )
            self._verify_crc = False
            return
        rc = int(setter(self._handle, ctypes.c_int32(1 if flag else 0)))
        if rc != 0:
            raise RuntimeError(f"ayaka_io_daemon_set_verify_crc failed with status {rc}")
        self._verify_crc = flag

    @property
    def backend(self) -> str:
        if self._handle is None:
            return "closed"
        raw = self._lib.ayaka_io_daemon_backend_name(self._handle)
        return raw.decode("ascii", errors="replace") if raw else "unknown"

    def req_flag_dev_ptr(self, layer_id: int) -> int:
        return self.doorbells_dev_ptr + layer_id * self.DOORBELL_STRIDE_BYTES + self.REQ_FLAG_OFFSET

    def done_flag_dev_ptr(self, layer_id: int) -> int:
        return (
            self.doorbells_dev_ptr + layer_id * self.DOORBELL_STRIDE_BYTES + self.DONE_FLAG_OFFSET
        )

    def error_code_dev_ptr(self, layer_id: int) -> int:
        return (
            self.doorbells_dev_ptr + layer_id * self.DOORBELL_STRIDE_BYTES + self.ERROR_CODE_OFFSET
        )

    def doorbell_error_code(self, layer_id: int) -> int:
        """Read the signed ``error_code`` from pinned UVA ``AyakaLayerDoorbell[layer_id]``."""
        if self._handle is None or self.doorbells_host_ptr == 0:
            return 0
        raw = ctypes.c_uint32.from_address(
            self.doorbells_host_ptr + layer_id * self.DOORBELL_STRIDE_BYTES + self.ERROR_CODE_OFFSET
        ).value
        return int(ctypes.c_int32(raw).value)

    def cmd_dev_ptr(self, layer_id: int) -> int:
        return self.cmds_dev_ptr + layer_id * self.CMD_STRIDE_BYTES

    def cmd_host_ptr(self, layer_id: int) -> int:
        return self.cmds_host_ptr + layer_id * self.CMD_STRIDE_BYTES

    def wake(self) -> None:
        if self._handle is not None:
            self._lib.ayaka_io_daemon_wake(self._handle)

    def stream_signal_req(self, layer_id: int, stream_ptr: int) -> None:
        """GPU stream signals ``req_flag[layer_id] = 1`` (CUDA-Graph-safe)."""
        rc = int(
            self._lib.ayaka_doorbell_stream_write32_ptr(
                ctypes.c_uint64(self.req_flag_dev_ptr(layer_id)),
                ctypes.c_uint32(1),
                ctypes.c_void_p(stream_ptr),
            )
        )
        if rc != 0:
            raise RuntimeError(f"ayaka_doorbell_stream_write32_ptr(req) failed: {rc}")

    def stream_wait_and_rearm(self, layer_id: int, stream_ptr: int) -> None:
        """GPU stream waits ``done_flag[layer_id] == 1`` (0% SM spin), then resets to 0."""
        ptr = ctypes.c_uint64(self.done_flag_dev_ptr(layer_id))
        rc1 = int(
            self._lib.ayaka_doorbell_stream_wait_eq32_ptr(
                ptr, ctypes.c_uint32(1), ctypes.c_void_p(stream_ptr)
            )
        )
        rc2 = int(
            self._lib.ayaka_doorbell_stream_write32_ptr(
                ptr, ctypes.c_uint32(0), ctypes.c_void_p(stream_ptr)
            )
        )
        if rc1 != 0 or rc2 != 0:
            raise RuntimeError(f"stream_wait_and_rearm failed: wait={rc1}, clear={rc2}")

    def enqueue_bg_write(self, arena_offset: int, ring_byte_offset: int, nbytes: int) -> bool:
        """Enqueue a LOW-priority Seal-Once write into the lock-free SPSC ring."""
        if self._handle is None:
            return False
        rc = int(
            self._lib.ayaka_io_daemon_enqueue_bg_write(
                self._handle,
                ctypes.c_uint64(arena_offset),
                ctypes.c_uint64(ring_byte_offset),
                ctypes.c_uint32(nbytes),
            )
        )
        return rc == 0

    def drain_bg_writes(self, *, timeout_ms: int = 5000) -> bool:
        if self._handle is None:
            return True
        rc = int(
            self._lib.ayaka_io_daemon_drain_bg_writes(self._handle, ctypes.c_uint32(timeout_ms))
        )
        return rc == 0

    def bg_inflight(self) -> int:
        """Number of background writes queued but not yet completed by the daemon."""
        if self._handle is None or not hasattr(self._lib, "ayaka_io_daemon_bg_inflight"):
            return 0
        return int(self._lib.ayaka_io_daemon_bg_inflight(self._handle))

    def stats(self) -> IoDaemonStats:
        if self._handle is None:
            return IoDaemonStats(0, 0, 0, 0, 0, 0)
        raw = _AyakaIoDaemonStatsC()
        self._lib.ayaka_io_daemon_stats(self._handle, ctypes.byref(raw))
        return IoDaemonStats(
            total_requests=int(raw.total_requests),
            zero_miss_fastpaths=int(raw.zero_miss_fastpaths),
            total_pages_read=int(raw.total_pages_read),
            total_sqes_issued=int(raw.total_sqes_issued),
            total_bg_writes=int(raw.total_bg_writes),
            total_errors=int(raw.total_errors),
        )

    def close(self) -> None:
        if self._handle is not None:
            self._lib.ayaka_io_daemon_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()
