"""L3 NVMe Direct I/O KV & GDN-state checkpoint store (4 KiB-aligned, atomic publish, LRU).

Persists sealed/raw KV blocks and GDN recurrent-state checkpoints onto local NVMe SSDs:
- Every payload is framed with a 4 KiB-aligned header + zero-padded 4 KiB body so Direct I/O
  (Windows 11 ``IoRing`` / Win10 overlapped ``FILE_FLAG_NO_BUFFERING`` / Linux ``io_uring`` /
  ``O_DIRECT``) transfers without page-cache pollution.
- Writes go to a temporary file and publish atomically via :func:`os.replace` so concurrent
  readers or crashes never see half-written blocks.
- Maintains an LRU index bounded by ``max_bytes`` and ``min_free_bytes`` disk headroom.

Importing this module does not import torch.
"""

from __future__ import annotations

import ctypes
import shutil
import struct
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from ayaka.utils.math_utils import div_ceil
from ayaka.utils.validation import require_int

__all__ = [
    "DISK_KV_ALIGN_BYTES",
    "DiskEntryKind",
    "DiskKVStats",
    "DiskKVStore",
    "direct_io_backend_name",
    "probe_large_pages",
]

#: Mandatory sector/page alignment for Direct I/O (Windows IoRing / Linux O_DIRECT).
DISK_KV_ALIGN_BYTES: Final[int] = 4096

_MAGIC: Final[bytes] = b"AYAKAKV1"
_HEADER_FMT: Final[str] = "<8sBBHIQ"  # magic(8), kind(1), pad(1), ver(2), flags(4), payload_len(8)
_HEADER_SIZE: Final[int] = struct.calcsize(_HEADER_FMT)


class DiskEntryKind:
    """Kind tags stored in the 4 KiB-aligned disk entry header."""

    KV_BLOCK: Final[int] = 1
    GDN_STATE: Final[int] = 2


@dataclass(frozen=True, slots=True)
class DiskKVStats:
    """Live L3 disk cache occupancy and hit/miss counters."""

    backend: str
    num_entries: int
    used_bytes: int
    max_bytes: int
    hits: int
    misses: int
    writes: int
    evictions: int


def _load_native_io() -> ctypes.CDLL | None:
    """Resolve the staged native shared library exposing Direct I/O C ABI if compiled."""
    lib_dir = Path(__file__).resolve().parents[1] / "ops" / "backends" / "cuda" / "_lib"
    names = ("ayaka_cuda_kernels.dll", "libayaka_cuda_kernels.so", "libayaka_cuda_kernels.dylib")
    for name in names:
        candidate = lib_dir / name
        if candidate.is_file():
            try:
                lib = ctypes.CDLL(str(candidate))
                fn_name = lib.ayaka_direct_io_backend_name
                fn_name.argtypes = []
                fn_name.restype = ctypes.c_char_p
                fn_read = lib.ayaka_direct_read_aligned
                fn_read.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_uint64,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                ]
                fn_read.restype = ctypes.c_int32
                fn_write = lib.ayaka_direct_write_aligned
                fn_write.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_uint64,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                ]
                fn_write.restype = ctypes.c_int32
                fn_lp = lib.ayaka_probe_large_pages
                fn_lp.argtypes = [ctypes.POINTER(ctypes.c_int32)]
                fn_lp.restype = ctypes.c_int64
                return lib
            except (OSError, AttributeError):
                return None
    return None


def direct_io_backend_name() -> str:
    """Return active L3 Direct I/O backend name (e.g. ``win_ioring`` or ``python_aligned``)."""
    lib = _load_native_io()
    if lib is not None:
        raw = lib.ayaka_direct_io_backend_name()
        if raw:
            return raw.decode("ascii", errors="replace")
    return "python_aligned"


def probe_large_pages() -> tuple[int, bool]:
    """Return ``(large_page_bytes, privilege_granted)`` from the OS / native probe."""
    lib = _load_native_io()
    if lib is not None:
        flag = ctypes.c_int32(0)
        size = int(lib.ayaka_probe_large_pages(ctypes.byref(flag)))
        return size, bool(flag.value)
    return 0, False


def _aligned_size(nbytes: int) -> int:
    return div_ceil(nbytes, DISK_KV_ALIGN_BYTES) * DISK_KV_ALIGN_BYTES


def _alloc_aligned_buffer(size: int) -> tuple[bytearray, int, int]:
    """Allocate a bytearray containing a ``DISK_KV_ALIGN_BYTES``-aligned slice of ``size`` bytes."""
    raw = bytearray(size + DISK_KV_ALIGN_BYTES)
    base_addr = ctypes.addressof(ctypes.c_char.from_buffer(raw))
    rem = base_addr % DISK_KV_ALIGN_BYTES
    offset = 0 if rem == 0 else (DISK_KV_ALIGN_BYTES - rem)
    return raw, offset, base_addr + offset


def _encode_frame(kind: int, payload: bytes) -> tuple[bytearray, int, int, int]:
    total_raw = _HEADER_SIZE + len(payload)
    aligned = _aligned_size(total_raw)
    buf, off, addr = _alloc_aligned_buffer(aligned)
    header = struct.pack(_HEADER_FMT, _MAGIC, kind, 0, 1, 0, len(payload))
    buf[off : off + _HEADER_SIZE] = header
    buf[off + _HEADER_SIZE : off + _HEADER_SIZE + len(payload)] = payload
    return buf, off, addr, aligned


def _decode_frame(raw: memoryview, expected_kind: int) -> bytes:
    if len(raw) < _HEADER_SIZE:
        raise ValueError("corrupt L3 disk cache entry: truncated header")
    magic, kind, _pad, ver, _flags, payload_len = struct.unpack(
        _HEADER_FMT, raw[:_HEADER_SIZE]
    )
    if magic != _MAGIC or ver != 1:
        raise ValueError("corrupt L3 disk cache entry: invalid magic or version")
    if kind != expected_kind:
        raise ValueError(f"entry kind mismatch: expected {expected_kind}, got {kind}")
    end = _HEADER_SIZE + payload_len
    if end > len(raw):
        raise ValueError("corrupt L3 disk cache entry: truncated payload")
    return bytes(raw[_HEADER_SIZE:end])


class DiskKVStore:
    """4 KiB-aligned L3 NVMe store for KV blocks and GDN state checkpoints with LRU eviction."""

    def __init__(
        self,
        root: Path | str,
        *,
        max_bytes: int = 8 * 1024**3,
        min_free_bytes: int = 256 * 1024**2,
        use_native_direct_io: bool = True,
    ) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._max_bytes = require_int(max_bytes, "max_bytes", minimum=DISK_KV_ALIGN_BYTES)
        self._min_free_bytes = require_int(min_free_bytes, "min_free_bytes", minimum=0)
        self._native = _load_native_io() if use_native_direct_io else None
        self._backend = (
            self._native.ayaka_direct_io_backend_name().decode("ascii", errors="replace")
            if self._native is not None
            else "python_aligned"
        )
        self._lru: OrderedDict[str, tuple[Path, int]] = OrderedDict()
        self._used_bytes = 0
        self._hits = 0
        self._misses = 0
        self._writes = 0
        self._evictions = 0

    @property
    def root(self) -> Path:
        return self._root

    @property
    def backend(self) -> str:
        return self._backend

    def stats(self) -> DiskKVStats:
        return DiskKVStats(
            backend=self._backend,
            num_entries=len(self._lru),
            used_bytes=self._used_bytes,
            max_bytes=self._max_bytes,
            hits=self._hits,
            misses=self._misses,
            writes=self._writes,
            evictions=self._evictions,
        )

    def _entry_key(self, kind: int, digest: bytes) -> str:
        prefix = "kv" if kind == DiskEntryKind.KV_BLOCK else "gdn"
        return f"{prefix}_{digest.hex()}"

    def _entry_path(self, key: str) -> Path:
        return self._root / f"{key}.ayk"

    def _evict_for(self, needed_bytes: int) -> None:
        while self._lru and (self._used_bytes + needed_bytes > self._max_bytes):
            _old_key, (old_path, old_size) = self._lru.popitem(last=False)
            self._used_bytes -= old_size
            self._evictions += 1
            old_path.unlink(missing_ok=True)
        if self._min_free_bytes > 0:
            while self._lru:
                free = shutil.disk_usage(self._root).free
                if free >= self._min_free_bytes + needed_bytes:
                    break
                _old_key, (old_path, old_size) = self._lru.popitem(last=False)
                self._used_bytes -= old_size
                self._evictions += 1
                old_path.unlink(missing_ok=True)

    def _put_raw(self, kind: int, digest: bytes, payload: bytes) -> bool:
        key = self._entry_key(kind, digest)
        buf, off, addr, aligned = _encode_frame(kind, payload)
        if aligned > self._max_bytes:
            return False
        if key in self._lru:
            old_path, old_size = self._lru.pop(key)
            self._used_bytes -= old_size
            old_path.unlink(missing_ok=True)
        self._evict_for(aligned)
        final_path = self._entry_path(key)
        tmp_path = self._root / f".tmp_{key}_{uuid.uuid4().hex}.part"
        wrote_native = False
        if self._native is not None:
            rc = int(
                self._native.ayaka_direct_write_aligned(
                    str(tmp_path).encode("utf-8"),
                    0,
                    ctypes.c_void_p(addr),
                    aligned,
                )
            )
            wrote_native = rc == 0
        if not wrote_native:
            with tmp_path.open("wb") as fh:
                fh.write(memoryview(buf)[off : off + aligned])
        tmp_path.replace(final_path)
        self._lru[key] = (final_path, aligned)
        self._used_bytes += aligned
        self._writes += 1
        return True

    def _get_raw(self, kind: int, digest: bytes) -> bytes | None:
        key = self._entry_key(kind, digest)
        entry = self._lru.get(key)
        if entry is None:
            path = self._entry_path(key)
            if not path.is_file():
                self._misses += 1
                return None
            size = path.stat().st_size
            entry = (path, size)
            self._lru[key] = entry
            self._used_bytes += size
        path, size = entry
        if not path.is_file() or size < _HEADER_SIZE:
            self._lru.pop(key, None)
            self._used_bytes = max(0, self._used_bytes - size)
            self._misses += 1
            return None
        self._lru.move_to_end(key)

        read_native = False
        if self._native is not None and (size % DISK_KV_ALIGN_BYTES) == 0:
            buf, off, addr = _alloc_aligned_buffer(size)
            rc = int(
                self._native.ayaka_direct_read_aligned(
                    str(path).encode("utf-8"),
                    0,
                    ctypes.c_void_p(addr),
                    size,
                )
            )
            if rc == 0:
                read_native = True
                data = _decode_frame(memoryview(buf)[off : off + size], kind)
                self._hits += 1
                return data
        if not read_native:
            raw = path.read_bytes()
            data = _decode_frame(memoryview(raw), kind)
            self._hits += 1
            return data
        return None

    def put_block(self, digest: bytes, payload: bytes) -> bool:
        """Persist a KV/SealKV block keyed by ``digest`` (4 KiB-aligned atomic publish)."""
        return self._put_raw(DiskEntryKind.KV_BLOCK, digest, payload)

    def get_block(self, digest: bytes) -> bytes | None:
        """Load a persisted KV/SealKV block by ``digest``, or ``None`` on miss."""
        return self._get_raw(DiskEntryKind.KV_BLOCK, digest)

    def put_state(self, digest: bytes, payload: bytes) -> bool:
        """Persist a GDN recurrent-state checkpoint keyed by ``digest``."""
        return self._put_raw(DiskEntryKind.GDN_STATE, digest, payload)

    def get_state(self, digest: bytes) -> bytes | None:
        """Load a persisted GDN recurrent-state checkpoint by ``digest``, or ``None``."""
        return self._get_raw(DiskEntryKind.GDN_STATE, digest)

    def delete(self, digest: bytes, *, kind: int = DiskEntryKind.KV_BLOCK) -> bool:
        """Remove one persisted entry if present."""
        key = self._entry_key(kind, digest)
        entry = self._lru.pop(key, None)
        if entry is None:
            return False
        path, size = entry
        self._used_bytes = max(0, self._used_bytes - size)
        path.unlink(missing_ok=True)
        return True

    def clear(self) -> None:
        """Delete every entry tracked by this store."""
        for _key, (path, _size) in self._lru.items():
            path.unlink(missing_ok=True)
        self._lru.clear()
        self._used_bytes = 0
