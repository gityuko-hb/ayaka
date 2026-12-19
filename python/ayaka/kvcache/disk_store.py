"""Bounded filesystem cache for KV blocks and recurrent state checkpoints."""

from __future__ import annotations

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
]

#: File sizes include padding to whole 4 KiB pages.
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
    """Live disk cache occupancy and hit/miss counters."""

    backend: str
    num_entries: int
    used_bytes: int
    max_bytes: int
    hits: int
    misses: int
    writes: int
    evictions: int


def _aligned_size(nbytes: int) -> int:
    return div_ceil(nbytes, DISK_KV_ALIGN_BYTES) * DISK_KV_ALIGN_BYTES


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
    """Single-owner directory of page-aligned cache records with bounded storage."""

    def __init__(
        self,
        root: Path | str,
        *,
        max_bytes: int = 8 * 1024**3,
        min_free_bytes: int = 256 * 1024**2,
    ) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._max_bytes = require_int(max_bytes, "max_bytes", minimum=DISK_KV_ALIGN_BYTES)
        self._min_free_bytes = require_int(min_free_bytes, "min_free_bytes", minimum=0)
        self._backend = "python_aligned"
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
        header = struct.pack(_HEADER_FMT, _MAGIC, kind, 0, 2, zlib.crc32(payload), len(payload))
        try:
            with temporary.open("xb") as file:
                file.write(header)
                file.write(payload)
                file.write(bytes(size - len(payload) - len(header)))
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
            data = _decode_frame(memoryview(path.read_bytes()), kind)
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
