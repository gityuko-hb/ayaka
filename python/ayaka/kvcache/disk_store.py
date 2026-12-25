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

import contextlib
import ctypes
import math
import os
import re
import shutil
import struct
import sys
import threading
import time
import uuid
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Final

from ayaka.core.errors import ConfigError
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
#: Version 3 only, at the start of the payload: quota owner(16) and crc32 of header and owner(4).
#: Start-up trusts the owner after reading these few bytes, not the whole record.
_OWNER_FMT: Final[str] = "<16sI"
_OWNER_SIZE: Final[int] = struct.calcsize(_OWNER_FMT)
#: Windows cannot open a directory to flush it; ``os.replace`` is as durable as it gets there.
_SYNCS_DIRECTORY: Final[bool] = sys.platform != "win32"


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
    from ayaka.utils.native_lib import load_native_kernels

    lib = load_native_kernels()
    if lib is None:
        return None
    try:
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
    except AttributeError:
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


def _sync_directory(root: Path) -> None:
    """Flush the directory entry of a published record."""
    fd = os.open(root, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _lock_directory(root: Path) -> IO[bytes]:
    """Take the store's directory for this process until the returned file is closed."""
    owner = (root / ".ayaka_disk_kv.lock").open("a+b")
    try:
        if sys.platform == "win32":
            import msvcrt

            owner.seek(0)
            msvcrt.locking(owner.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError) as exc:
        owner.close()
        raise ConfigError(
            "host_memory.disk_kv_dir",
            "DIRECTORY_IN_USE",
            f"{root} is in use by another ayaka process; stop it or choose another directory",
        ) from exc
    except BaseException:
        owner.close()
        raise
    return owner


def _encode_frame(kind: int, payload: bytes, owner: bytes = b"") -> tuple[bytearray, int, int, int]:
    """An aligned record: version 3 with the quota ``owner`` in front, version 2 without one."""
    if owner:
        length = _OWNER_SIZE + len(payload)
        fixed = struct.pack("<8sBBHQ", _MAGIC, kind, 0, 3, length)
        payload = struct.pack(_OWNER_FMT, owner, zlib.crc32(owner, zlib.crc32(fixed))) + payload
    version = 3 if owner else 2
    total_raw = _HEADER_SIZE + len(payload)
    aligned = _aligned_size(total_raw)
    buf, off, addr = _alloc_aligned_buffer(aligned)
    header = struct.pack(_HEADER_FMT, _MAGIC, kind, 0, version, zlib.crc32(payload), len(payload))
    buf[off : off + _HEADER_SIZE] = header
    buf[off + _HEADER_SIZE : off + _HEADER_SIZE + len(payload)] = payload
    return buf, off, addr, aligned


def _decode_frame(raw: memoryview, expected_kind: int) -> bytes:
    if len(raw) < _HEADER_SIZE:
        raise ValueError("corrupt disk cache entry: truncated header")
    magic, kind, _pad, ver, checksum, payload_len = struct.unpack(_HEADER_FMT, raw[:_HEADER_SIZE])
    if magic != _MAGIC or ver not in (2, 3):
        raise ValueError("corrupt disk cache entry: invalid magic or version")
    if kind != expected_kind:
        raise ValueError(f"entry kind mismatch: expected {expected_kind}, got {kind}")
    end = _HEADER_SIZE + payload_len
    if end > len(raw):
        raise ValueError("corrupt disk cache entry: truncated payload")
    payload = raw[_HEADER_SIZE:end]
    if len(raw) != _aligned_size(end) or zlib.crc32(payload) != checksum:
        raise ValueError("corrupt disk cache entry: invalid alignment or checksum")
    if ver == 3:
        if len(payload) < _OWNER_SIZE:
            raise ValueError("missing quota identity")
        payload = payload[_OWNER_SIZE:]
    return bytes(payload)


def _record_owner(path: Path, size: int, expected_kind: int) -> bytes | None:
    """The quota owner of a record whose header is sound, or ``None``. V2 uses a shared bucket.

    Reads a few bytes, not the payload: a damaged payload is a miss when it is read, and
    :func:`_payload_intact` checks it before a start-up evicts one record in favour of another.
    """
    with path.open("rb") as stream:
        header = stream.read(_HEADER_SIZE + _OWNER_SIZE)
    if len(header) < _HEADER_SIZE:
        return None
    magic, kind, pad, version, _, length = struct.unpack(_HEADER_FMT, header[:_HEADER_SIZE])
    if (
        magic != _MAGIC
        or kind != expected_kind
        or version not in (2, 3)
        or _aligned_size(_HEADER_SIZE + length) != size
    ):
        return None
    if version == 2:
        return b""
    if length < _OWNER_SIZE or len(header) != _HEADER_SIZE + _OWNER_SIZE:
        return None
    owner, checksum = struct.unpack(_OWNER_FMT, header[_HEADER_SIZE:])
    fixed = struct.pack("<8sBBHQ", magic, kind, pad, version, length)
    return owner if zlib.crc32(owner, zlib.crc32(fixed)) == checksum else None


def _payload_intact(path: Path) -> bool:
    """Whether the payload of a record with a sound header matches its checksum."""
    with path.open("rb") as stream:
        *_, checksum, remaining = struct.unpack(_HEADER_FMT, stream.read(_HEADER_SIZE))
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
        exclusive: bool = False,
        ttl_seconds: float | None = None,
        fsync: bool = False,
        max_tenant_bytes: int | None = None,
    ) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._max_bytes = require_int(max_bytes, "max_bytes", minimum=DISK_KV_ALIGN_BYTES)
        self._min_free_bytes = require_int(min_free_bytes, "min_free_bytes", minimum=0)
        self._tenant_cap = (
            None
            if max_tenant_bytes is None
            else require_int(max_tenant_bytes, "max_tenant_bytes", minimum=DISK_KV_ALIGN_BYTES)
        )
        self._owners: dict[str, bytes] = {}
        self._tenant_usage: dict[bytes, int] = {}
        self._tenant_lrus: dict[bytes, OrderedDict[str, None]] = {}
        self._publishing: dict[str, int] = {}
        self._next_publish_token = 0
        self._clear_epoch = 0
        self._closed = False
        self._lock = threading.RLock()
        if ttl_seconds is not None and not (math.isfinite(ttl_seconds) and ttl_seconds > 0):
            raise ValueError("ttl_seconds must be positive and finite when set")
        self._ttl_ns: int | None = (
            max(1, int(ttl_seconds * 1e9)) if ttl_seconds is not None else None
        )
        self._fsync = bool(fsync)
        self._owner_file: IO[bytes] | None = _lock_directory(self._root) if exclusive else None
        self._native = _load_native_io() if use_native_direct_io else None
        self._backend = (
            self._native.ayaka_direct_io_backend_name().decode("ascii", errors="replace")
            if self._native is not None
            else "python_aligned"
        )
        self._lru: OrderedDict[str, tuple[Path, int, int]] = OrderedDict()
        self._used_bytes = 0
        self._hits = 0
        self._misses = 0
        self._writes = 0
        self._evictions = 0
        now_ns = time.time_ns()
        # Rebuild from complete published entries. A new session starts in write order.
        entries: list[tuple[int, Path, int, bytes]] = []
        for path in self._root.iterdir():
            # Only this store owns the directory. Leave unrelated and linked files alone.
            if re.fullmatch(r"\.(kv|gdn)_[0-9a-f]{32}\.[0-9a-f]{32}\.part", path.name):
                with contextlib.suppress(OSError):
                    if not path.is_symlink() and path.is_file():
                        path.unlink(missing_ok=True)
                continue
            if not re.fullmatch(r"(kv|gdn)_[0-9a-f]{32}\.ayk", path.name):
                continue
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                info = path.stat()
                if self._ttl_ns is not None and (now_ns - info.st_mtime_ns) >= self._ttl_ns:
                    path.unlink(missing_ok=True)
                    continue
                kind = (
                    DiskEntryKind.KV_BLOCK
                    if path.name.startswith("kv_")
                    else DiskEntryKind.GDN_STATE
                )
                owner_id = (
                    None
                    if info.st_size > self._max_bytes
                    else _record_owner(path, info.st_size, kind)
                )
                if owner_id is None or (
                    self._tenant_cap is not None and info.st_size > self._tenant_cap
                ):
                    path.unlink(missing_ok=True)
                    continue
            except OSError:
                continue
            entries.append((info.st_mtime_ns, path, info.st_size, owner_id))
        if self._over_budget(entries):
            # A smaller limit than last time: do not evict a good record for a damaged one.
            entries = [entry for entry in entries if self._keep_intact(entry[1])]
        for mtime_ns, path, size, owner_id in sorted(entries):
            self._index(path.stem, path, size, mtime_ns, owner_id)

    def _over_budget(self, entries: list[tuple[int, Path, int, bytes]]) -> bool:
        """Whether indexing ``entries`` would evict some of them."""
        used: dict[bytes, int] = {}
        for _, _, size, owner in entries:
            used[owner] = used.get(owner, 0) + size
        if sum(used.values()) > self._max_bytes:
            return True
        return self._tenant_cap is not None and max(used.values(), default=0) > self._tenant_cap

    @staticmethod
    def _keep_intact(path: Path) -> bool:
        """Whether a record found at start-up is intact; a damaged one is deleted."""
        try:
            if _payload_intact(path):
                return True
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return False

    @property
    def root(self) -> Path:
        return self._root

    @property
    def backend(self) -> str:
        return self._backend

    def stats(self) -> DiskKVStats:
        with self._lock:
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

    def contains_block(self, digest: bytes) -> bool:
        """Return True if a KV block for ``digest`` is currently indexed in this store."""
        return self._contains(DiskEntryKind.KV_BLOCK, digest)

    def contains_state(self, digest: bytes) -> bool:
        """Return True if a GDN state checkpoint for ``digest`` is indexed in this store."""
        return self._contains(DiskEntryKind.GDN_STATE, digest)

    def _contains(self, kind: int, digest: bytes) -> bool:
        key = self._entry_key(kind, digest)
        with self._lock:
            if self._closed or key not in self._lru or key in self._publishing:
                return False
            if self._ttl_ns is not None and time.time_ns() - self._lru[key][2] >= self._ttl_ns:
                self._remove(key)
                return False
            return True

    def _entry_key(self, kind: int, digest: bytes) -> str:
        if len(digest) != 16:
            raise ValueError("a cache digest must contain 16 bytes")
        if kind not in (DiskEntryKind.KV_BLOCK, DiskEntryKind.GDN_STATE):
            raise ValueError("unknown record kind")
        prefix = "kv" if kind == DiskEntryKind.KV_BLOCK else "gdn"
        return f"{prefix}_{digest.hex()}"

    def _entry_path(self, key: str) -> Path:
        return self._root / f"{key}.ayk"

    def _remove(self, key: str) -> bool:
        try:
            self._lru[key][0].unlink(missing_ok=True)
        except PermissionError:
            return False
        self._forget(key)
        return True

    def _forget(self, key: str) -> None:
        self._publishing.pop(key, None)
        _, size, _ = self._lru.pop(key)
        self._used_bytes -= size
        if self._tenant_cap is not None:
            owner = self._owners.pop(key)
            self._tenant_usage[owner] -= size
            tenant_lru = self._tenant_lrus[owner]
            tenant_lru.pop(key)
            if not self._tenant_usage[owner]:
                del self._tenant_usage[owner]
                del self._tenant_lrus[owner]

    def _index(self, key: str, path: Path, size: int, stamp: int, owner: bytes) -> None:
        if key in self._lru:
            self._forget(key)
        self._lru[key] = (path, size, stamp)
        self._used_bytes += size
        if self._tenant_cap is not None:
            self._owners[key] = owner
            self._tenant_usage[owner] = self._tenant_usage.get(owner, 0) + size
            tenant_lru = self._tenant_lrus.setdefault(owner, OrderedDict())
            tenant_lru[key] = None
            # Evict this tenant first, before enforcing the global LRU budget.
            while self._tenant_usage.get(owner, 0) > self._tenant_cap:
                victim = next(iter(tenant_lru))
                if victim != key and victim not in self._publishing and self._remove(victim):
                    self._evictions += 1
                    continue
                for cand in list(tenant_lru):
                    if self._tenant_usage.get(owner, 0) <= self._tenant_cap:
                        break
                    if cand == key or cand in self._publishing:
                        continue
                    if self._remove(cand):
                        self._evictions += 1
                break
        self._trim(protect_key=key)

    def prune_expired(self) -> int:
        """Remove all entries whose age exceeds ``ttl_seconds`` and return count removed."""
        if self._ttl_ns is None:
            return 0
        now_ns = time.time_ns()
        removed = 0
        with self._lock:
            if self._closed:
                return 0
            expired = [
                k
                for k, (_, _, ts) in self._lru.items()
                if k not in self._publishing and (now_ns - ts) >= self._ttl_ns
            ]
            for key in expired:
                if self._remove(key):
                    removed += 1
        return removed

    def close(self) -> None:
        """Release the exclusive directory lock if held."""
        with self._lock:
            self._closed = True
            self._publishing.clear()
            owner = self._owner_file
            self._owner_file = None
        if owner is not None:
            with contextlib.suppress(OSError):
                owner.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def _trim(self, protect_key: str | None = None) -> None:
        while self._used_bytes > self._max_bytes:
            victim = next(iter(self._lru))
            if victim != protect_key and victim not in self._publishing and self._remove(victim):
                self._evictions += 1
                continue
            for cand in list(self._lru):
                if self._used_bytes <= self._max_bytes:
                    break
                if cand == protect_key or cand in self._publishing:
                    continue
                if self._remove(cand):
                    self._evictions += 1
            break

    def _put_raw(self, kind: int, digest: bytes, payload: bytes, tenant: bytes = b"") -> bool:
        key = self._entry_key(kind, digest)
        if self._tenant_cap is None:
            tenant = b""
        if tenant and len(tenant) != 16:
            raise ValueError("a quota identity must contain 16 bytes")
        size = _aligned_size(_HEADER_SIZE + (_OWNER_SIZE if tenant else 0) + len(payload))
        with self._lock:
            if (
                self._closed
                or size > self._max_bytes
                or (self._tenant_cap is not None and size > self._tenant_cap)
                or shutil.disk_usage(self._root).free < self._min_free_bytes + size
            ):
                return False
            existing = None if key in self._publishing else self._lru.get(key)
            existing_owner = self._owners.get(key, b"") if self._tenant_cap is not None else b""
        frame_buf, off, addr, aligned = _encode_frame(kind, payload, tenant)
        frame_bytes = memoryview(frame_buf)[off : off + aligned]
        if (
            self._ttl_ns is None
            and existing is not None
            and existing[1] == size
            and existing_owner == tenant
        ):
            try:
                identical = (
                    not existing[0].is_symlink()
                    and memoryview(existing[0].read_bytes()) == frame_bytes
                )
            except OSError:
                identical = False
            if identical:
                with self._lock:
                    if (
                        not self._closed
                        and key not in self._publishing
                        and self._lru.get(key) is existing
                    ):
                        self._lru.move_to_end(key)
                        if self._tenant_cap is not None:
                            self._tenant_lrus[tenant].move_to_end(key)
                        self._writes += 1
                        return True
        target = self._entry_path(key)
        temporary = self._root / f".{key}.{uuid.uuid4().hex}.part"
        try:
            if (
                self._native is None
                or self._native.ayaka_direct_write_aligned(
                    str(temporary).encode("utf-8"), 0, ctypes.c_void_p(addr), aligned
                )
                != 0
            ):
                with temporary.open("wb") as stream:
                    stream.write(frame_bytes)
                    if self._fsync:
                        stream.flush()
                        os.fsync(stream.fileno())
            elif self._fsync:
                with temporary.open("r+b") as stream:
                    os.fsync(stream.fileno())
            needs_dir_fsync = self._fsync and _SYNCS_DIRECTORY
            with self._lock:
                if self._closed:
                    return False
                stamp = temporary.stat().st_mtime_ns
                try:
                    temporary.replace(target)
                except PermissionError:
                    return False
                if not needs_dir_fsync:
                    self._index(key, target, size, stamp, tenant)
                    self._writes += 1
                    return True
                self._next_publish_token += 1
                publish_token = self._next_publish_token
                clear_epoch = self._clear_epoch
                self._publishing[key] = publish_token
            try:
                _sync_directory(self._root)
            except BaseException:
                with self._lock:
                    if self._publishing.get(key) == publish_token:
                        self._publishing.pop(key, None)
                raise
            with self._lock:
                is_current = self._publishing.get(key) == publish_token
                if is_current:
                    self._publishing.pop(key, None)
                if self._closed or self._clear_epoch != clear_epoch:
                    return False
                if not is_current:
                    return False
                self._index(key, target, size, stamp, tenant)
                self._writes += 1
                return True
        finally:
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)

    def _get_raw(self, kind: int, digest: bytes) -> bytes | None:
        key = self._entry_key(kind, digest)
        with self._lock:
            entry = self._lru.get(key)
            if self._closed or entry is None or key in self._publishing:
                self._misses += 1
                return None
            path, size, mtime_ns = entry
            if self._ttl_ns is not None and (time.time_ns() - mtime_ns) >= self._ttl_ns:
                self._remove(key)
                self._misses += 1
                return None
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
        except (OSError, ValueError):
            with self._lock:
                if not self._closed and self._lru.get(key) is entry and key not in self._publishing:
                    self._remove(key)
                self._misses += 1
            return None
        with self._lock:
            if self._closed or self._lru.get(key) is not entry or key in self._publishing:
                self._misses += 1
                return None
            self._lru.move_to_end(key)
            if self._tenant_cap is not None:
                owner = self._owners.get(key)
                if owner is not None:
                    self._tenant_lrus[owner].move_to_end(key)
            self._hits += 1
        return data

    def put_block(self, digest: bytes, payload: bytes, *, tenant: bytes = b"") -> bool:
        """Persist a KV/SealKV block keyed by ``digest`` (4 KiB-aligned atomic publish)."""
        return self._put_raw(DiskEntryKind.KV_BLOCK, digest, payload, tenant)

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
        with self._lock:
            if self._closed or key not in self._lru:
                return False
            return self._remove(key)

    def clear(self) -> None:
        """Delete every entry tracked by this store."""
        with self._lock:
            if not self._closed:
                for key in list(self._publishing):
                    with contextlib.suppress(OSError):
                        self._entry_path(key).unlink(missing_ok=True)
                self._publishing.clear()
                self._clear_epoch += 1
                for key in list(self._lru):
                    self._remove(key)
