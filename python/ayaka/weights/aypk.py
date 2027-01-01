"""Ayaka Local Packed Cache (``AYPK01``) — 4 KiB-aligned binary container for fast zero-copy load.

Pure Python (no ``torch`` import): designed as a deterministic local derived cache generated
from verified HuggingFace ``safetensors`` checkpoints under ``~/.cache/ayaka/packed/``.

Wire layout (little-endian)::

    [0, 80)            Fixed 80-byte header:
                       magic[8]=b"AYPK01\\x00\\x00" | version u32 (1) | flags u32 |
                       alignment u32 (4096) | tensor_count u32 | metadata_len u64 |
                       table_offset u64 | data_offset u64 | source_sha256[32]
    [80, 80+meta_len)  Canonical UTF-8 JSON metadata (<16 MiB; architecture, dtype, quant info)
    [table_offset, ..) Fixed 64-byte binary tensor directory (tensor_count entries, no JSON!)
    [str_pool, ..)     UTF-8 tensor names referenced by (name_offset, name_len)
    [data_offset, EOF) 4 KiB-aligned tensor payloads (zero-copy mmap compatible)

Every field is validated defensively before any tensor is read: magic, version, alignment,
source SHA-256 fingerprint, non-overlapping aligned byte ranges, and exact shape * dtype sizes.
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import struct
import uuid
import zlib
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, cast

from ayaka.core.errors import ModelLoadError
from ayaka.utils.dtypes import DType
from ayaka.utils.math_utils import align_up
from ayaka.utils.mmap_utils import advise_random, advise_sequential
from ayaka.utils.parsing import parse_json_strict

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from os import PathLike
    from types import TracebackType

__all__ = [
    "AYPK_ALIGNMENT",
    "AYPK_LAYOUT_EXPERT_SLAB",
    "AYPK_LAYOUT_LUT3",
    "AYPK_LAYOUT_MARLIN_W4",
    "AYPK_LAYOUT_PACKED_INT4",
    "AYPK_LAYOUT_RHT_LUT3",
    "AYPK_LAYOUT_ROW_MAJOR",
    "AYPK_LAYOUT_STACKED_3D",
    "AYPK_MAGIC",
    "AYPK_VERSION",
    "EXPERT_SLAB_SUFFIX",
    "AypkFile",
    "AypkPayload",
    "AypkTensorEntry",
    "compute_source_fingerprint",
    "packed_cache_directory",
    "write_aypk",
]

#: The raw bytes of one tensor, or a function that returns them when the writer gets to it.
type AypkPayload = bytes | memoryview | Callable[[], bytes | memoryview]

AYPK_MAGIC: Final = b"AYPK01\x00\x00"
AYPK_VERSION: Final = 1
AYPK_ALIGNMENT: Final = 4096

AYPK_LAYOUT_ROW_MAJOR: Final = 0
AYPK_LAYOUT_STACKED_3D: Final = 1
AYPK_LAYOUT_MARLIN_W4: Final = 2
AYPK_LAYOUT_LUT3: Final = 3
AYPK_LAYOUT_RHT_LUT3: Final = 4
AYPK_LAYOUT_EXPERT_SLAB: Final = 5
AYPK_LAYOUT_PACKED_INT4: Final = 6
EXPERT_SLAB_SUFFIX: Final = ".experts.__slab__"

_HEADER_STRUCT: Final = struct.Struct("<8sIIIIQQQ32s")  # exact 80 bytes
_ENTRY_STRUCT: Final = struct.Struct("<QIHBBB7x4IQQI4x")  # exact 64 bytes
_METADATA_LIMIT: Final = 16 * 2**20
_MAX_TENSORS: Final = 250_000
#: Most bytes of a shard's header that the fingerprint reads, the limit of the format itself.
_SOURCE_HEADER_LIMIT: Final = 100 * 2**20
_MAX_NDIM: Final = 4
_CACHE_VARIABLE: Final = "AYAKA_CACHE_DIR"

_DTYPE_TO_CODE: Final[dict[DType, int]] = {
    DType.FP64: 1,
    DType.FP32: 2,
    DType.FP16: 3,
    DType.BF16: 4,
    DType.FP8_E4M3: 5,
    DType.FP8_E5M2: 6,
    DType.INT64: 7,
    DType.INT32: 8,
    DType.INT8: 9,
    DType.UINT8: 10,
    DType.BOOL: 11,
}
_CODE_TO_DTYPE: Final[dict[int, DType]] = {v: k for k, v in _DTYPE_TO_CODE.items()}


def _bad(path: Path, message: str, **context: object) -> ModelLoadError:
    return ModelLoadError(f"{path}: {message}", context={"path": str(path), **context})


def _name_hash64(name: str) -> int:
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for dim in shape:
        n *= dim
    return n


@dataclass(frozen=True, slots=True)
class AypkTensorEntry:
    """Validated metadata for one tensor stored inside an ``AYPK01`` file."""

    name: str
    dtype: DType
    shape: tuple[int, ...]
    layout: int
    offset: int
    nbytes: int
    crc32: int

    @property
    def end(self) -> int:
        return self.offset + self.nbytes


def packed_cache_directory() -> Path:
    """Where derived ``.ayaka`` packed caches live: ``$AYAKA_CACHE_DIR/packed``."""
    root = os.environ.get(_CACHE_VARIABLE)
    if root:
        return Path(root).expanduser() / "packed"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "ayaka" / "packed"


def _safetensors_header(path: Path) -> bytes:
    """The header of a shard as it is stored; whoever loads the shard checks what it says."""
    with path.open("rb") as handle:
        prefix = handle.read(8)
        length = int.from_bytes(prefix, "little")
        return prefix + handle.read(min(length, _SOURCE_HEADER_LIMIT))


def compute_source_fingerprint(
    directory: Path,
    *,
    compute_dtype: str,
    quant_tag: str = "none",
) -> bytes:
    """Compute a fast deterministic 32-byte SHA-256 fingerprint of a safetensors directory.

    Hashes ``config.json`` bytes together with sorted shard ``(name, size, mtime_ns)`` and header,
    compute dtype, quantization tag, and ``AYPK_VERSION``. No payload is read: weights that were
    changed in place, with the time of the file put back, go unnoticed.
    """
    h = hashlib.sha256()
    h.update(f"aypk-v{AYPK_VERSION}|{compute_dtype}|{quant_tag}\n".encode())
    cfg_path = directory / "config.json"
    if cfg_path.is_file():
        h.update(cfg_path.read_bytes())
    idx_path = directory / "model.safetensors.index.json"
    if idx_path.is_file():
        h.update(idx_path.read_bytes())
    for shard in sorted(directory.glob("*.safetensors")):
        if shard.is_file():
            st = shard.stat()
            h.update(f"{shard.name}:{st.st_size}:{st.st_mtime_ns}\n".encode())
            h.update(_safetensors_header(shard))
    return h.digest()


def _check_length(
    name: str, dtype: DType, shape: tuple[int, ...], payload: bytes | memoryview
) -> int:
    """The byte length of ``payload``, which must be what ``shape`` and ``dtype`` need."""
    nbytes = payload.nbytes if isinstance(payload, memoryview) else len(payload)
    expected = (_numel(shape) * dtype.bits) // 8
    if nbytes != expected:
        raise ValueError(
            f"tensor {name!r} byte length {nbytes} disagrees with shape {list(shape)} "
            f"of {dtype.label} ({expected} bytes)"
        )
    return nbytes


def write_aypk(
    path: str | PathLike[str],
    tensors: Iterable[tuple[str, DType, tuple[int, ...], int, AypkPayload]],
    *,
    source_sha256: bytes,
    metadata: Mapping[str, Any] | None = None,
    alignment: int = AYPK_ALIGNMENT,
    fsync: bool = True,
    compute_crc: bool = True,
) -> int:
    """Atomically write an ``AYPK01`` packed file and return its total byte size.

    Each element in ``tensors`` is ``(name, dtype, shape, layout_code, payload)``. A payload is the
    raw bytes or a function that returns them. Functions are called in order, one at a time, right
    before their bytes are written: a caller that packs a model larger than its free memory passes
    functions, and the writer never holds more than one tensor.
    Writes to a temporary sibling file, optionally calls ``os.fsync``, and publishes via
    atomic ``Path.replace`` so interrupted writes never leave a corrupt cache behind.
    """
    target = Path(path)
    if len(source_sha256) != 32:
        raise ValueError(f"source_sha256 must be 32 bytes, got {len(source_sha256)}")
    if alignment < 64 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a power of 2 >= 64, got {alignment}")

    items = list(tensors)
    if len(items) > _MAX_TENSORS:
        raise ValueError(f"too many tensors ({len(items)} > {_MAX_TENSORS})")

    meta_bytes = json.dumps(dict(metadata or {}), sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    if len(meta_bytes) > _METADATA_LIMIT:
        raise ValueError("AYPK metadata exceeds limit")

    seen_names: set[str] = set()
    str_pool = bytearray()
    name_spans: list[tuple[int, int]] = []
    for name, dtype, shape, _layout, raw in items:
        if not name or name in seen_names:
            raise ValueError(f"invalid or duplicate tensor name {name!r}")
        if dtype not in _DTYPE_TO_CODE:
            raise ValueError(f"dtype {dtype.label!r} cannot be stored in AYPK01")
        if len(shape) > _MAX_NDIM:
            raise ValueError(f"tensor {name!r} has ndim={len(shape)} > {_MAX_NDIM}")
        if not callable(raw):
            _check_length(name, dtype, shape, raw)
        seen_names.add(name)
        enc = name.encode("utf-8")
        if len(enc) > 65535:
            raise ValueError(f"tensor name {name!r} exceeds 65535 UTF-8 bytes")
        name_spans.append((len(str_pool), len(enc)))
        str_pool.extend(enc)

    table_offset = align_up(_HEADER_STRUCT.size + len(meta_bytes), 64)
    table_bytes = len(items) * _ENTRY_STRUCT.size
    data_offset = align_up(table_offset + table_bytes + len(str_pool), alignment)

    header = _HEADER_STRUCT.pack(
        AYPK_MAGIC,
        AYPK_VERSION,
        1 if compute_crc else 0,
        alignment,
        len(items),
        len(meta_bytes),
        table_offset,
        data_offset,
        source_sha256,
    )

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex}.part"
    try:
        with tmp.open("wb") as handle:
            handle.write(header)
            handle.write(meta_bytes)
            if handle.tell() < table_offset:
                handle.write(b"\x00" * (table_offset - handle.tell()))
            handle.write(b"\x00" * table_bytes)  # filled in below, once the checksums are known
            handle.write(str_pool)
            handle.write(b"\x00" * (data_offset - handle.tell()))
            directory_blob = bytearray()
            for (name, dtype, shape, layout, raw), (n_off, n_len) in zip(
                items, name_spans, strict=True
            ):
                offset = align_up(handle.tell(), alignment)
                handle.write(b"\x00" * (offset - handle.tell()))
                payload = raw() if callable(raw) else raw
                nbytes = _check_length(name, dtype, shape, payload)
                handle.write(payload)
                crc = zlib.crc32(payload) & 0xFFFFFFFF if compute_crc else 0
                del payload
                if nbytes == 0:
                    handle.write(b"\x00")  # keeps the offsets of two tensors apart
                padded_shape = (*shape, 0, 0, 0, 0)[:_MAX_NDIM]
                directory_blob.extend(
                    _ENTRY_STRUCT.pack(
                        _name_hash64(name),
                        n_off,
                        n_len,
                        _DTYPE_TO_CODE[dtype],
                        layout & 0xFF,
                        len(shape),
                        *padded_shape,
                        offset,
                        nbytes,
                        crc,
                    )
                )
            total_written = handle.tell()
            handle.seek(table_offset)
            handle.write(directory_blob)
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        tmp.replace(target)
        return total_written
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


class AypkFile:
    """Defensive reader for an ``AYPK01`` packed cache with O(1) binary directory lookup."""

    def __init__(
        self,
        path: str | PathLike[str],
        *,
        expected_source_sha256: bytes | None = None,
    ) -> None:
        self.path = Path(path)
        self._mapping: mmap.mmap | None = None
        self._closed = False
        self._detached = False
        try:
            with self.path.open("rb") as handle:
                status = os.fstat(handle.fileno())
                self.size = status.st_size
                #: With ``size``, what tells this file from one that takes its place later.
                self.mtime_ns = status.st_mtime_ns
                if self.size < _HEADER_STRUCT.size:
                    raise _bad(self.path, f"file too small ({self.size} bytes)")
                raw_header = handle.read(_HEADER_STRUCT.size)
                (
                    magic,
                    version,
                    flags,
                    alignment,
                    tensor_count,
                    meta_len,
                    table_offset,
                    data_offset,
                    source_sha256,
                ) = _HEADER_STRUCT.unpack(raw_header)
                if magic != AYPK_MAGIC:
                    raise _bad(self.path, f"invalid AYPK magic {magic!r}")
                if version != AYPK_VERSION:
                    raise _bad(self.path, f"unsupported AYPK version {version}")
                if alignment < 64 or (alignment & (alignment - 1)) != 0:
                    raise _bad(self.path, f"invalid alignment {alignment}")
                if tensor_count > _MAX_TENSORS:
                    raise _bad(self.path, f"tensor_count {tensor_count} exceeds limit")
                if meta_len > _METADATA_LIMIT:
                    raise _bad(self.path, f"metadata_len {meta_len} exceeds limit")
                if expected_source_sha256 is not None and source_sha256 != expected_source_sha256:
                    raise _bad(
                        self.path,
                        "source_sha256 mismatch (checkpoint changed since cache was packed)",
                    )
                table_bytes = tensor_count * _ENTRY_STRUCT.size
                if (
                    table_offset < _HEADER_STRUCT.size + meta_len
                    or table_offset + table_bytes > data_offset
                    or data_offset > self.size
                ):
                    raise _bad(self.path, "corrupt section offsets in AYPK header")

                raw_meta = handle.read(meta_len)
                handle.seek(table_offset)
                raw_table = handle.read(table_bytes)
                str_pool_len = data_offset - (table_offset + table_bytes)
                raw_strings = handle.read(str_pool_len)
        except OSError as exc:
            raise _bad(self.path, f"cannot read AYPK file: {exc}") from exc

        try:
            meta_obj = parse_json_strict(raw_meta.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise _bad(self.path, f"corrupt AYPK metadata JSON: {exc}") from exc
        if not isinstance(meta_obj, dict):
            raise _bad(self.path, "AYPK metadata must be a JSON object")

        self.version = version
        self.flags = flags
        self.alignment = alignment
        self.source_sha256 = source_sha256
        self.metadata: Mapping[str, Any] = MappingProxyType(cast("dict[str, Any]", meta_obj))

        entries: list[AypkTensorEntry] = []
        by_name: dict[str, AypkTensorEntry] = {}
        for idx in range(tensor_count):
            (
                name_hash,
                n_off,
                n_len,
                dtype_code,
                layout_code,
                ndim,
                s0,
                s1,
                s2,
                s3,
                d_off,
                d_nbytes,
                crc32,
            ) = _ENTRY_STRUCT.unpack_from(raw_table, idx * _ENTRY_STRUCT.size)
            if n_off + n_len > len(raw_strings) or n_len == 0:
                raise _bad(self.path, f"entry {idx}: name span out of bounds")
            try:
                name = raw_strings[n_off : n_off + n_len].decode("utf-8")
            except UnicodeDecodeError as exc:
                raise _bad(self.path, f"entry {idx}: invalid UTF-8 name") from exc
            if _name_hash64(name) != name_hash:
                raise _bad(self.path, f"entry {name!r}: name hash mismatch")
            if name in by_name:
                raise _bad(self.path, f"duplicate tensor {name!r}")
            dtype = _CODE_TO_DTYPE.get(dtype_code)
            if dtype is None:
                raise _bad(self.path, f"entry {name!r}: unknown dtype code {dtype_code}")
            if ndim > _MAX_NDIM:
                raise _bad(self.path, f"entry {name!r}: invalid ndim {ndim}")
            shape = (s0, s1, s2, s3)[:ndim]
            expected_bytes = (_numel(shape) * dtype.bits) // 8
            if d_nbytes != expected_bytes:
                raise _bad(
                    self.path,
                    f"entry {name!r}: byte size {d_nbytes} disagrees with "
                    f"{list(shape)} {dtype.label}",
                )
            if d_off < data_offset or d_off % alignment != 0 or d_off + d_nbytes > self.size:
                raise _bad(self.path, f"entry {name!r}: payload range out of bounds or unaligned")
            entry = AypkTensorEntry(
                name=name,
                dtype=dtype,
                shape=shape,
                layout=layout_code,
                offset=d_off,
                nbytes=d_nbytes,
                crc32=crc32,
            )
            entries.append(entry)
            by_name[name] = entry

        entries.sort(key=lambda e: (e.offset, e.end))
        prev: AypkTensorEntry | None = None
        for entry in entries:
            if entry.nbytes == 0:
                continue
            if prev is not None and entry.offset < prev.end:
                raise _bad(
                    self.path,
                    f"overlapping payloads for {prev.name!r} and {entry.name!r}",
                )
            prev = entry
        self.tensors: Mapping[str, AypkTensorEntry] = MappingProxyType(by_name)

    def map(self, *, random: bool = False) -> None:
        """Map the file now. :meth:`read` does so on first use, which is for one thread only."""
        self._map_file(random=random)

    def mapping(self) -> mmap.mmap:
        """Return the active read-only mapping, opening it on first use."""
        return self._map_file()

    @property
    def has_checksums(self) -> bool:
        """Whether the writer stored a CRC32 with every tensor."""
        return bool(self.flags & 1)

    def _map_file(self, *, random: bool = False) -> mmap.mmap:
        if self._closed:
            raise ValueError(f"{self.path}: file is closed")
        if self._mapping is None:
            try:
                with self.path.open("rb") as handle:
                    mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
                    mtime_ns = os.fstat(handle.fileno()).st_mtime_ns
            except (OSError, ValueError) as exc:
                raise _bad(self.path, f"cannot map AYPK file: {exc}") from exc
            if (len(mapping), mtime_ns) != (self.size, self.mtime_ns):
                mapping.close()
                raise _bad(self.path, "the AYPK file changed after its header was read")
            if random:
                advise_random(mapping)
            else:
                advise_sequential(mapping)
            self._mapping = mapping
        return self._mapping

    def read(self, name: str) -> memoryview:
        """Return a zero-copy read-only memoryview for tensor ``name``."""
        entry = self.tensors[name]
        return memoryview(self._map_file())[entry.offset : entry.end]

    def verify_crc32(self, name: str) -> bool:
        """Verify stored CRC32 checksum of tensor ``name`` (returns True if CRC flag is unset)."""
        if not self.has_checksums:
            return True
        entry = self.tensors[name]
        view = self.read(name)
        try:
            return (zlib.crc32(view) & 0xFFFFFFFF) == entry.crc32
        finally:
            view.release()

    def detach_mapping(self) -> mmap.mmap:
        """Transfer ownership of the underlying ``mmap.mmap`` to a caller's ``MmapLease``."""
        mapping = self._map_file()
        self._mapping = None
        self._detached = True
        self._closed = True
        return mapping

    def close(self) -> None:
        """Unmap the file unless ownership was transferred via :meth:`detach_mapping`."""
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None
        self._closed = True

    def __enter__(self) -> AypkFile:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
