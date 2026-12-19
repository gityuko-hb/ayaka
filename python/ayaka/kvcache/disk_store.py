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
import re
import shutil
import struct
import uuid
import zlib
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
_HEADER_FMT: Final[str] = "<8sBBHIQ"  # magic(8), kind(1), pad(1), ver(2), crc32(4), payload_len(8)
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
    header = struct.pack(_HEADER_FMT, _MAGIC, kind, 0, 2, zlib.crc32(payload), len(payload))
    buf[off : off + _HEADER_SIZE] = header
    buf[off + _HEADER_SIZE : off + _HEADER_SIZE + len(payload)] = payload
    return buf, off, addr, aligned


def _decode_frame(raw: memoryview, expected_kind: int) -> bytes:
    if len(raw) < _HEADER_SIZE:
        raise ValueError("corrupt disk cache entry: truncated header")
    magic, kind, _pad, ver, checksum, payload_len = struct.unpack(_HEADER_FMT, raw[:_HEADER_SIZE])
    if magic != _MAGIC or ver != 2:
        raise ValueError("corrupt disk cache entry: invalid magic or version")
    if kind != expected_kind:
        raise ValueError(f"entry kind mismatch: expected {expected_kind}, got {kind}")
    end = _HEADER_SIZE + payload_len
    if end > len(raw):
        raise ValueError("corrupt disk cache entry: truncated payload")
    payload = raw[_HEADER_SIZE:end]
    if len(raw) != _aligned_size(end) or zlib.crc32(payload) != checksum:
        raise ValueError("corrupt disk cache entry: invalid alignment or checksum")
    return bytes(payload)


def _valid_record(path: Path, size: int, expected_kind: int) -> bool:
    """Stream the checksum during recovery. Version 1 has no integrity data."""
    with path.open("rb") as stream:
        header = stream.read(_HEADER_SIZE)
        if len(header) != _HEADER_SIZE:
            return False
        magic, kind, _, version, checksum, remaining = struct.unpack(_HEADER_FMT, header)
        if (magic, kind, version) != (_MAGIC, expected_kind, 2) or _aligned_size(
            _HEADER_SIZE + remaining
        ) != size:
            return False
        actual = 0
        while remaining:
            chunk = stream.read(min(remaining, 1024**2))
            if not chunk:
                return False
            actual = zlib.crc32(chunk, actual)
            remaining -= len(chunk)
        return actual == checksum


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
        # Rebuild from complete published entries. A new session starts in write order.
        entries: list[tuple[int, Path, int]] = []
        for path in self._root.iterdir():
            # Only this store owns the directory. Leave unrelated and linked files alone.
            if re.fullmatch(r"\.(kv|gdn)_[0-9a-f]{32}\.[0-9a-f]{32}\.part", path.name):
                if not path.is_symlink() and path.is_file():
                    path.unlink(missing_ok=True)
                continue
            if not re.fullmatch(r"(kv|gdn)_[0-9a-f]{32}\.ayk", path.name):
                continue
            if path.is_symlink() or not path.is_file():
                continue
            info = path.stat()
            kind = (
                DiskEntryKind.KV_BLOCK if path.name.startswith("kv_") else DiskEntryKind.GDN_STATE
            )
            # Check even the newest records before trimming good entries on restart.
            if info.st_size > self._max_bytes or not _valid_record(path, info.st_size, kind):
                path.unlink(missing_ok=True)
                continue
            entries.append((info.st_mtime_ns, path, info.st_size))
        for _, path, size in sorted(entries):
            self._lru[path.stem] = (path, size)
            self._used_bytes += size
        self._trim()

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
        if len(digest) != 16:
            raise ValueError("a cache digest must contain 16 bytes")
        if kind not in (DiskEntryKind.KV_BLOCK, DiskEntryKind.GDN_STATE):
            raise ValueError("unknown record kind")
        prefix = "kv" if kind == DiskEntryKind.KV_BLOCK else "gdn"
        return f"{prefix}_{digest.hex()}"

    def _entry_path(self, key: str) -> Path:
        return self._root / f"{key}.ayk"

    def _remove(self, key: str) -> None:
        path, size = self._lru[key]
        path.unlink(missing_ok=True)
        del self._lru[key]
        self._used_bytes -= size

    def _trim(self) -> None:
        while self._used_bytes > self._max_bytes:
            self._remove(next(iter(self._lru)))
            self._evictions += 1

    def _put_raw(self, kind: int, digest: bytes, payload: bytes) -> bool:
        key = self._entry_key(kind, digest)
        size = _aligned_size(_HEADER_SIZE + len(payload))
        if (
            size > self._max_bytes
            or shutil.disk_usage(self._root).free < self._min_free_bytes + size
        ):
            return False
        target = self._entry_path(key)
        temporary = self._root / f".{key}.{uuid.uuid4().hex}.part"
        buf, off, addr, aligned = _encode_frame(kind, payload)
        try:
            if (
                self._native is None
                or self._native.ayaka_direct_write_aligned(
                    str(temporary).encode("utf-8"), 0, ctypes.c_void_p(addr), aligned
                )
                != 0
            ):
                temporary.write_bytes(memoryview(buf)[off : off + aligned])
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        old = self._lru.pop(key, None)
        if old is not None:
            self._used_bytes -= old[1]
        self._lru[key] = (target, size)
        self._used_bytes += size
        self._writes += 1
        self._trim()
        return True

    def _get_raw(self, kind: int, digest: bytes) -> bytes | None:
        key = self._entry_key(kind, digest)
        entry = self._lru.get(key)
        if entry is None:
            self._misses += 1
            return None
        path, size = entry
        try:
            if path.is_symlink() or size % DISK_KV_ALIGN_BYTES or path.stat().st_size != size:
                raise ValueError("invalid cache entry")
            if self._native is not None:
                buf, off, addr = _alloc_aligned_buffer(size)
                if (
                    self._native.ayaka_direct_read_aligned(
                        str(path).encode("utf-8"), 0, ctypes.c_void_p(addr), size
                    )
                    == 0
                ):
                    raw = memoryview(buf)[off : off + size]
                else:
                    raw = memoryview(path.read_bytes())
            else:
                raw = memoryview(path.read_bytes())
            data = _decode_frame(raw, kind)
        except (FileNotFoundError, ValueError):
            self._remove(key)
            self._misses += 1
            return None
        self._lru.move_to_end(key)
        self._hits += 1
        return data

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
