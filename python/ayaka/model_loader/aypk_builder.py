"""Streaming ``AYPK01`` builder with ``AYPK_LAYOUT_EXPERT_SLAB = 5`` and Tee-Pack support.

Two build paths share one cancellable :class:`AypkBuildHandle` contract:

1. **Standalone streaming transcoder** (:func:`start_aypk_build`): constructs the model on the
   ``meta`` device only (0 B weight RAM), pre-allocates ``.ayaka.part`` with ``posix_fallocate``
   (or ``ftruncate``), streams safetensors directly into destination offsets (zero ``torch.cat``)
   while reusing one ``[E, slab_bytes]`` buffer across MoE layers (bounded temp RAM <= 2 GiB),
   computes CRC32 on hot buffers, and atomically publishes via ``Path.replace``.
2. **Streaming Tee-Pack** (:class:`TeePackWriter`): hooks into the stripe loader during a
   cache-miss ``pack_cache="auto"`` load so arrived bytes are written asynchronously from a
   bounded queue to ``.ayaka.part`` (0 extra disk reads, 0 GPU D2H copies, non-blocking TTFT).
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import logging
import os
import queue
import struct
import sys
import threading
import time
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import numpy as np
import torch

from ayaka.core.errors import CancelledError, ModelLoadError, UnsupportedFeatureError
from ayaka.memory.expert_format import (
    ExpertSlabLayout,
    ExpertWeightFormat,
    compute_expert_slab_layout,
    expert_weight_format_from_quant,
)
from ayaka.memory.placement import SLICE_ALIGNMENT
from ayaka.utils.dtypes import DType
from ayaka.utils.math_utils import align_up
from ayaka.utils.shard_file import ShardFile
from ayaka.weights.aypk import (
    AYPK_ALIGNMENT,
    AYPK_LAYOUT_EXPERT_SLAB,
    AYPK_LAYOUT_PACKED_INT4,
    AYPK_LAYOUT_ROW_MAJOR,
    AYPK_LAYOUT_STACKED_3D,
    AYPK_MAGIC,
    AYPK_VERSION,
    EXPERT_SLAB_SUFFIX,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from ayaka.layers.ffn.moe import StackedExperts
    from ayaka.model_loader.packer import PackReport
    from ayaka.models.base import CausalLM
    from ayaka.weights.tensor import TensorRef

__all__ = [
    "PACKED_BUFFERS",
    "AypkBuildHandle",
    "AypkBuildProgress",
    "MoeSlabInfo",
    "TeePackWriter",
    "build_expert_slab_spec",
    "build_packed_int4_spec",
    "expands_experts",
    "model_moe_slab_specs",
    "start_aypk_build",
    "validate_expert_slab_spec",
    "validate_packed_int4_spec",
]

logger = logging.getLogger(__name__)

_HEADER_STRUCT: Final = struct.Struct("<8sIIIIQQQ32s")  # exact 80 bytes
_ENTRY_STRUCT: Final = struct.Struct("<QIHBBB7x4IQQI4x")  # exact 64 bytes
_METADATA_LIMIT: Final = 16 * 2**20
_MAX_NDIM: Final = 4
#: Name endings of the buffers that hold checkpoint data; every other buffer is computed.
PACKED_BUFFERS: Final = ("_scale", "lut3_codebook")
_TEE_QUEUE_DEPTH: Final = 4
_SLAB_SPEC_SCHEMA: Final = 1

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

_TORCH_TO_DTYPE: Final[dict[torch.dtype, DType]] = {
    torch.float64: DType.FP64,
    torch.float32: DType.FP32,
    torch.float16: DType.FP16,
    torch.bfloat16: DType.BF16,
    torch.float8_e4m3fn: DType.FP8_E4M3,
    torch.float8_e5m2: DType.FP8_E5M2,
    torch.int64: DType.INT64,
    torch.int32: DType.INT32,
    torch.int8: DType.INT8,
    torch.uint8: DType.UINT8,
    torch.bool: DType.BOOL,
}

type BuildState = Literal["running", "done", "cancelled", "failed"]


@dataclass(frozen=True, slots=True)
class AypkBuildProgress:
    """Snapshot of an in-flight or completed :class:`AypkBuildHandle`."""

    tensors_done: int
    tensors_total: int
    bytes_written: int
    bytes_total: int
    state: BuildState
    error: str | None = None


@dataclass(frozen=True, slots=True)
class _PlannedEntry:
    name: str
    dtype: DType
    shape: tuple[int, ...]
    layout: int
    offset: int
    nbytes: int
    name_offset: int
    name_len: int


@dataclass(frozen=True, slots=True)
class MoeSlabInfo:
    """The slab of one MoE layer: ``layer_idx`` counts MoE layers, not all layers."""

    prefix: str
    layer_idx: int
    num_experts: int
    layout: ExpertSlabLayout
    slab_name: str
    owned_names: frozenset[str]


def _name_hash64(name: str) -> int:
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for dim in shape:
        n *= dim
    return n


def build_expert_slab_spec(layout: ExpertSlabLayout) -> dict[str, int | str]:
    """Serializable metadata dictionary binding ``AYPK_LAYOUT_EXPERT_SLAB`` bytes to ABI."""
    return {
        "schema": _SLAB_SPEC_SCHEMA,
        "align_bytes": SLICE_ALIGNMENT,
        "hidden_size": layout.hidden,
        "intermediate_size": layout.inner,
        "weight_format": layout.format.name,
        "compute_dtype": layout.compute_dtype.label,
        "gate_up_at": layout.gate_up_at,
        "gate_up_scale_at": layout.gate_up_scale_at,
        "gate_up_zp_at": layout.gate_up_zp_at,
        "down_at": layout.down_at,
        "down_scale_at": layout.down_scale_at,
        "down_zp_at": layout.down_zp_at,
        "slab_bytes": layout.slab_bytes,
    }


def validate_expert_slab_spec(
    path: Path,
    metadata: Mapping[str, Any],
    expected_layout: ExpertSlabLayout,
) -> None:
    """Refuse an ``AYPK_LAYOUT_EXPERT_SLAB`` file whose layout metadata disagrees with runtime."""
    raw = metadata.get("expert_slab_spec")
    if not isinstance(raw, dict):
        raise ModelLoadError(
            f"{path}: missing or invalid 'expert_slab_spec' metadata for AYPK_LAYOUT_EXPERT_SLAB",
            context={"path": str(path)},
        )
    raw_map = cast("Mapping[str, object]", raw)
    expected = build_expert_slab_spec(expected_layout)
    for key, want in expected.items():
        got = raw_map.get(key)
        if got != want:
            raise ModelLoadError(
                f"{path}: expert_slab_spec.{key} is {got!r}, expected {want!r}",
                context={
                    "path": str(path),
                    "field": key,
                    "got": repr(got),
                    "expected": repr(want),
                },
            )


def _model_packed_int4_info(
    model: CausalLM,
) -> tuple[frozenset[str], dict[str, int], dict[str, int | str | bool] | None]:
    """Identify W4A16 packed INT4 parameters, their fusion dims, and ABI metadata spec."""
    from ayaka.layers.linear import Linear
    from ayaka.layers.quantization.w4a16 import W4A16Method

    packed_names: set[str] = set()
    part_dims: dict[str, int] = {}
    spec: dict[str, int | str | bool] | None = None
    quant_modules = 0
    for mod_name, mod in cast("Iterable[tuple[str, torch.nn.Module]]", model.named_modules()):
        if not isinstance(mod, Linear) or not isinstance(mod.method, W4A16Method):
            continue
        quant_modules += 1
        prefix = f"{mod_name}." if mod_name else ""
        packed_names.add(f"{prefix}weight")
        if mod.weight_zero_point is not None:
            packed_names.add(f"{prefix}weight_zero_point")
        for sfx in ("weight", "weight_scale", "weight_zero_point"):
            part_dims[f"{prefix}{sfx}"] = mod.method.part_dim(sfx)
        if spec is None:
            fmt = mod.method.format
            spec = {
                "schema": 1,
                "producer": "" if fmt is None else fmt.producer,
                "packing": mod.method.packing,
                "group_size": 0 if fmt is None or fmt.group_size is None else fmt.group_size,
                "symmetric": False if fmt is None else fmt.symmetric,
                "zp_offset": 0 if fmt is None else fmt.zp_offset,
            }
    if spec is not None:
        spec["quant_modules"] = quant_modules
    return frozenset(packed_names), part_dims, spec


def build_packed_int4_spec(model: CausalLM) -> dict[str, int | str | bool] | None:
    """Return serializable ``packed_int4_spec`` metadata if ``model`` has W4A16 INT4 layers."""
    return _model_packed_int4_info(model)[2]


def validate_packed_int4_spec(
    path: Path,
    metadata: Mapping[str, Any],
    model: CausalLM,
) -> None:
    """Refuse an ``AYPK_LAYOUT_PACKED_INT4`` file whose quantization ABI disagrees with runtime."""
    expected = build_packed_int4_spec(model)
    if expected is None:
        raise ModelLoadError(
            f"{path}: file contains AYPK_LAYOUT_PACKED_INT4 entries but runtime model has no "
            "W4A16 INT4 layers",
            context={"path": str(path)},
        )
    raw = metadata.get("packed_int4_spec")
    if not isinstance(raw, dict):
        raise ModelLoadError(
            f"{path}: missing or invalid 'packed_int4_spec' metadata for AYPK_LAYOUT_PACKED_INT4",
            context={"path": str(path)},
        )
    raw_map = cast("Mapping[str, object]", raw)
    for key, want in expected.items():
        got = raw_map.get(key)
        if got != want:
            raise ModelLoadError(
                f"{path}: packed_int4_spec.{key} is {got!r}, expected {want!r}",
                context={
                    "path": str(path),
                    "field": key,
                    "got": repr(got),
                    "expected": repr(want),
                },
            )


def _block_expert_quant(model: CausalLM, prefix: str) -> Any:
    plan = getattr(model, "quant_plan", None)
    if plan is not None:
        return plan.format_for(f"{prefix}.experts")
    return model.quant_format


def model_moe_slab_specs(model: CausalLM) -> tuple[MoeSlabInfo, ...]:
    """Resolve uniform ``ExpertSlabLayout`` descriptors for all MoE blocks, if supported."""
    from ayaka.layers.ffn.moe import MoEBlock

    blocks: list[tuple[str, MoEBlock]] = [
        (prefix, mod)
        for prefix, mod in cast("Iterable[tuple[str, torch.nn.Module]]", model.named_modules())
        if isinstance(mod, MoEBlock)
    ]
    if not blocks:
        return ()

    params = dict(model.named_parameters())
    resolved_formats: set[tuple[ExpertWeightFormat, int, int]] = set()
    infos: list[MoeSlabInfo] = []
    for layer_idx, (prefix, block) in enumerate(blocks):
        q = _block_expert_quant(model, prefix)
        if q is None:
            p = params.get(f"{prefix}.experts.gate_up_proj")
            comp = (
                _TORCH_TO_DTYPE.get(p.dtype, model.compute_dtype)
                if p is not None
                else model.compute_dtype
            )
            wfmt, gs, zpo = expert_weight_format_from_quant(None, comp)
        else:
            wfmt, gs, zpo = expert_weight_format_from_quant(q, model.compute_dtype)
        # Only unquantized floats and block-128 FP8 currently match ExpertSlabs streaming layout.
        if wfmt not in (
            ExpertWeightFormat.FP32,
            ExpertWeightFormat.BF16,
            ExpertWeightFormat.FP16,
            ExpertWeightFormat.FP8_BLOCK128,
        ):
            return ()
        if wfmt is ExpertWeightFormat.FP8_BLOCK128 and (
            block.experts.hidden_size % 128 or block.experts.intermediate_size % 128
        ):
            return ()
        resolved_formats.add((wfmt, gs, zpo))
        layout = compute_expert_slab_layout(
            block.experts.hidden_size,
            block.experts.intermediate_size,
            wfmt,
            model.compute_dtype,
        )
        owned = {
            f"{prefix}.experts.gate_up_proj",
            f"{prefix}.experts.down_proj",
        }
        if wfmt is ExpertWeightFormat.FP8_BLOCK128:
            owned.add(f"{prefix}.experts.gate_up_scale")
            owned.add(f"{prefix}.experts.down_scale")
        infos.append(
            MoeSlabInfo(
                prefix=prefix,
                layer_idx=layer_idx,
                num_experts=block.experts.num_experts,
                layout=layout,
                slab_name=f"{prefix}{EXPERT_SLAB_SUFFIX}",
                owned_names=frozenset(owned),
            )
        )
    if len(resolved_formats) != 1:
        return ()
    return tuple(infos)


def expands_experts(experts: StackedExperts, layout: ExpertSlabLayout) -> bool:
    """Whether the model multiplied 8-bit experts by their scales, to hold them in 16 bit or more.

    Nothing in memory then has the bytes that ``layout`` stores.
    """
    is_fp8 = layout.format is ExpertWeightFormat.FP8_BLOCK128
    return is_fp8 and experts.gate_up_proj.dtype.itemsize > 1


def _zero_slab_padding(slab: torch.Tensor, layout: ExpertSlabLayout) -> None:
    """Zero inter-slice padding gaps so CRC32 is deterministic across allocators."""
    spans: list[tuple[int, int]] = []
    elem_w = 1 if layout.format is ExpertWeightFormat.FP8_BLOCK128 else 2
    if layout.format is ExpertWeightFormat.FP32:
        elem_w = 4
    gu_bytes = 2 * layout.inner * layout.hidden * elem_w
    dn_bytes = layout.hidden * layout.inner * elem_w
    spans.append((layout.gate_up_at, layout.gate_up_at + gu_bytes))
    spans.append((layout.down_at, layout.down_at + dn_bytes))
    if layout.gate_up_scale_at >= 0:
        gus_bytes = (2 * layout.inner // 128) * (layout.hidden // 128) * 4
        spans.append((layout.gate_up_scale_at, layout.gate_up_scale_at + gus_bytes))
    if layout.down_scale_at >= 0:
        dns_bytes = (layout.hidden // 128) * (layout.inner // 128) * 4
        spans.append((layout.down_scale_at, layout.down_scale_at + dns_bytes))
    spans.sort()
    cursor = 0
    for start, end in spans:
        if start > cursor:
            slab[:, cursor:start].zero_()
        cursor = max(cursor, end)
    if cursor < layout.slab_bytes:
        slab[:, cursor : layout.slab_bytes].zero_()


def _preallocate_file(fd: int, total_size: int) -> None:
    fallocate = getattr(os, "posix_fallocate", None)
    if fallocate is not None and total_size > 0:
        with contextlib.suppress(OSError):
            fallocate(fd, 0, total_size)
            return
    os.ftruncate(fd, total_size)


_PWRITE_CHUNK_BYTES: Final[int] = 8 * 2**20
_SYNC_WINDOW_BYTES: Final[int] = 32 * 2**20
_SYNC_FILE_RANGE_WAIT_BEFORE: Final[int] = 1
_SYNC_FILE_RANGE_WRITE: Final[int] = 2
_SYNC_FILE_RANGE_WAIT_AFTER: Final[int] = 4

_libc_sync_file_range: Any = None
_libc_sync_checked = False


def _get_sync_file_range() -> Any:
    global _libc_sync_file_range, _libc_sync_checked
    if _libc_sync_checked:
        return _libc_sync_file_range
    _libc_sync_checked = True
    if sys.platform != "linux":
        return None
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        fn = getattr(libc, "sync_file_range", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint]
            fn.restype = ctypes.c_int
            _libc_sync_file_range = fn
    except OSError:
        _libc_sync_file_range = None
    return _libc_sync_file_range


class _StreamingWriteWindow:
    """Sliding writeback + ``POSIX_FADV_DONTNEED`` evictor capping dirty pages to <= 64 MiB."""

    def __init__(self, fd: int, *, window_bytes: int = _SYNC_WINDOW_BYTES) -> None:
        self._fd = fd
        self._window_bytes = window_bytes
        self._sync_fn = _get_sync_file_range()
        self._fadvise = getattr(os, "posix_fadvise", None)
        self._dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        self._pending: list[tuple[int, int]] = []
        self._pending_bytes = 0
        self._inflight: list[tuple[int, int]] = []

    def record(self, offset: int, nbytes: int) -> None:
        if nbytes <= 0 or (self._sync_fn is None and self._fadvise is None):
            return
        self._pending.append((offset, nbytes))
        self._pending_bytes += nbytes
        if self._pending_bytes >= self._window_bytes:
            self._advance()

    def _evict(self, spans: list[tuple[int, int]]) -> None:
        wait_flags = (
            _SYNC_FILE_RANGE_WAIT_BEFORE | _SYNC_FILE_RANGE_WRITE | _SYNC_FILE_RANGE_WAIT_AFTER
        )
        for off, sz in spans:
            if self._sync_fn is not None:
                self._sync_fn(self._fd, off, sz, wait_flags)
            if self._fadvise is not None and self._dontneed is not None:
                with contextlib.suppress(OSError):
                    self._fadvise(self._fd, off, sz, self._dontneed)

    def _advance(self) -> None:
        if self._inflight:
            self._evict(self._inflight)
            self._inflight = []
        if self._pending:
            if self._sync_fn is not None:
                for off, sz in self._pending:
                    self._sync_fn(self._fd, off, sz, _SYNC_FILE_RANGE_WRITE)
            self._inflight = self._pending
            self._pending = []
            self._pending_bytes = 0

    def flush(self) -> None:
        if self._inflight:
            self._evict(self._inflight)
            self._inflight = []
        if self._pending:
            self._evict(self._pending)
            self._pending = []
            self._pending_bytes = 0


def _pwrite(fd: int, data: memoryview, offset: int) -> int | None:
    """Positioned write when supported by the OS, else ``None``."""
    if sys.platform != "win32":
        fn = cast(
            "Callable[[int, memoryview, int], int] | None",
            getattr(os, "pwrite", None),
        )
        if fn is not None:
            return fn(fd, data, offset)
    return None


def _pread(fd: int, size: int, offset: int) -> bytes | None:
    """Positioned read when supported by the OS, else ``None``."""
    if sys.platform != "win32":
        fn = cast(
            "Callable[[int, int, int], bytes] | None",
            getattr(os, "pread", None),
        )
        if fn is not None:
            return fn(fd, size, offset)
    return None


def _pwrite_all(
    fd: int,
    data: memoryview,
    offset: int,
    *,
    cancel_event: threading.Event | None = None,
    write_gate: threading.Event | None = None,
    window: _StreamingWriteWindow | None = None,
) -> None:
    buf = data if data.ndim == 1 and data.itemsize == 1 else data.cast("B")
    done = 0
    total = len(buf)
    while done < total:
        if write_gate is not None:
            write_gate.wait()
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("AYPK write was cancelled")
        end = min(done + _PWRITE_CHUNK_BYTES, total)
        chunk_start = done
        while done < end:
            written = _pwrite(fd, buf[done:end], offset + done)
            if written is None:
                os.lseek(fd, offset + done, os.SEEK_SET)
                written = os.write(fd, buf[done:end])
            if written <= 0:
                raise OSError(f"short write at offset {offset + done}")
            done += written
        if window is not None:
            window.record(offset + chunk_start, done - chunk_start)


def _plan_container(
    specs: list[tuple[str, DType, tuple[int, ...], int]],
    *,
    alignment: int = AYPK_ALIGNMENT,
    metadata: Mapping[str, Any],
) -> tuple[list[_PlannedEntry], bytearray, bytes, int, int, int]:
    """Compute exact 4 KiB-aligned offsets, header metadata, table offset, and total size."""
    meta_bytes = json.dumps(dict(metadata), sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(meta_bytes) > _METADATA_LIMIT:
        raise ValueError("AYPK metadata exceeds limit")
    str_pool = bytearray()
    name_spans: list[tuple[int, int]] = []
    seen: set[str] = set()
    for name, dtype, shape, _layout in specs:
        if not name or name in seen:
            raise ValueError(f"invalid or duplicate tensor name {name!r}")
        if dtype not in _DTYPE_TO_CODE:
            raise ValueError(f"dtype {dtype.label!r} cannot be stored in AYPK01")
        if len(shape) > _MAX_NDIM:
            raise ValueError(f"tensor {name!r} has ndim={len(shape)} > {_MAX_NDIM}")
        seen.add(name)
        enc = name.encode("utf-8")
        if len(enc) > 65535:
            raise ValueError(f"tensor name {name!r} exceeds 65535 UTF-8 bytes")
        name_spans.append((len(str_pool), len(enc)))
        str_pool.extend(enc)

    table_offset = align_up(_HEADER_STRUCT.size + len(meta_bytes), 64)
    table_bytes = len(specs) * _ENTRY_STRUCT.size
    data_offset = align_up(table_offset + table_bytes + len(str_pool), alignment)
    cursor = data_offset
    planned: list[_PlannedEntry] = []
    for (name, dtype, shape, layout), (n_off, n_len) in zip(specs, name_spans, strict=True):
        offset = align_up(cursor, alignment)
        nbytes = (_numel(shape) * dtype.bits) // 8
        planned.append(
            _PlannedEntry(
                name=name,
                dtype=dtype,
                shape=shape,
                layout=layout,
                offset=offset,
                nbytes=nbytes,
                name_offset=n_off,
                name_len=n_len,
            )
        )
        cursor = offset + (nbytes if nbytes > 0 else 1)
    return planned, str_pool, meta_bytes, table_offset, data_offset, cursor


def _pack_directory(planned: list[_PlannedEntry], crcs: Mapping[str, int]) -> bytearray:
    blob = bytearray()
    for entry in planned:
        padded_shape = (*entry.shape, 0, 0, 0, 0)[:_MAX_NDIM]
        blob.extend(
            _ENTRY_STRUCT.pack(
                _name_hash64(entry.name),
                entry.name_offset,
                entry.name_len,
                _DTYPE_TO_CODE[entry.dtype],
                entry.layout & 0xFF,
                len(entry.shape),
                *padded_shape,
                entry.offset,
                entry.nbytes,
                crcs.get(entry.name, 0) & 0xFFFFFFFF,
            )
        )
    return blob


def _copy_bf16_to_fp32(src: memoryview, dst: memoryview) -> None:
    if len(src) == 0:
        return
    u16 = np.frombuffer(src, dtype="<u2")
    u32 = np.frombuffer(dst, dtype="<u4")
    np.left_shift(u16.astype(np.uint32), 16, out=u32)


def _convert_to_bytes(
    src_raw: memoryview, src_dtype: DType, dst_dtype: DType, shape: tuple[int, ...]
) -> bytes:
    if src_dtype is dst_dtype:
        return bytes(src_raw)
    if src_dtype is DType.BF16 and dst_dtype is DType.FP32:
        out = bytearray(len(src_raw) * 2)
        _copy_bf16_to_fp32(src_raw, memoryview(out))
        return bytes(out)
    t_src = torch.frombuffer(
        bytearray(src_raw), dtype=cast("torch.dtype", src_dtype.torch_dtype)
    ).reshape(shape)
    t_dst = t_src.to(dtype=cast("torch.dtype", dst_dtype.torch_dtype)).contiguous()
    return bytes(memoryview(t_dst.reshape(-1).view(torch.uint8).numpy()))


class _BuildControl:
    """Internal state controller shared between a builder worker and :class:`AypkBuildHandle`."""

    def __init__(
        self,
        *,
        source_dir: Path,
        output_path: Path,
        source_sha256: bytes,
        tmp_path: Path,
        tensors_total: int,
        bytes_total: int,
        cancel_event: threading.Event,
    ) -> None:
        self.source_dir = source_dir
        self.output_path = output_path
        self.source_sha256 = source_sha256
        self.tmp_path = tmp_path
        self.tensors_total = tensors_total
        self.bytes_total = bytes_total
        self.cancel_event = cancel_event
        self.write_gate = threading.Event()
        self.write_gate.set()
        self._lock = threading.Lock()
        self._tensors_done = 0
        self._bytes_written = 0
        self._state: BuildState = "running"
        self._error: BaseException | None = None
        self._report: PackReport | None = None
        self._thread: threading.Thread | None = None

    def attach_thread(self, thread: threading.Thread) -> None:
        self._thread = thread
        thread.start()

    def record_progress(self, nbytes: int, *, tensors: int = 1) -> None:
        with self._lock:
            self._tensors_done += tensors
            self._bytes_written += nbytes

    def finish(self, report: PackReport) -> None:
        with self._lock:
            self._report = report
            self._state = "done"

    def fail(self, exc: BaseException) -> None:
        with self._lock:
            self._error = exc
            self._state = "cancelled" if isinstance(exc, CancelledError) else "failed"

    def snapshot(self) -> AypkBuildProgress:
        with self._lock:
            return AypkBuildProgress(
                tensors_done=self._tensors_done,
                tensors_total=self.tensors_total,
                bytes_written=self._bytes_written,
                bytes_total=self.bytes_total,
                state=self._state,
                error=None if self._error is None else str(self._error),
            )

    def pause(self) -> None:
        self.write_gate.clear()

    def resume(self) -> None:
        self.write_gate.set()

    def cancel(self) -> None:
        self.cancel_event.set()
        self.write_gate.set()

    def wait(self, timeout: float | None = None) -> PackReport:
        self.resume()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                raise TimeoutError(f"AYPK build for {self.output_path} is still running")
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._report is None:
                raise ModelLoadError(f"AYPK build for {self.output_path} ended without a report")
            return self._report


class AypkBuildHandle:
    """Handle to a background standalone or Tee-Pack ``AYPK01`` build job."""

    def __init__(self, control: _BuildControl) -> None:
        self._control = control

    def progress(self) -> AypkBuildProgress:
        """Return a thread-safe snapshot of build progress."""
        return self._control.snapshot()

    def pause(self) -> None:
        """Temporarily pause background disk writes (e.g. during startup warmup)."""
        self._control.pause()

    def resume(self) -> None:
        """Resume background disk writes after a :meth:`pause`."""
        self._control.resume()

    def cancel(self) -> None:
        """Request cooperative cancellation and removal of the temporary ``.part`` file."""
        self._control.cancel()

    def wait(self, timeout: float | None = None) -> PackReport:
        """Block until the build completes and return its :class:`PackReport`."""
        return self._control.wait(timeout=timeout)


def _build_entries_for_model(
    model: CausalLM,
    bound: Mapping[str, TensorRef],
    *,
    expert_slab: bool,
) -> tuple[
    list[tuple[str, DType, tuple[int, ...], int]],
    tuple[MoeSlabInfo, ...],
    dict[str, Any],
    dict[str, list[tuple[str, int, int]]],
    dict[str, int],
]:
    """Compute container entries and map each parameter to its checkpoint parts."""
    slab_infos = model_moe_slab_specs(model) if expert_slab else ()
    slab_owned: set[str] = set()
    for info in slab_infos:
        slab_owned.update(info.owned_names)
    packed_int4_names, part_dims, packed_int4_spec = _model_packed_int4_info(model)

    specs: list[tuple[str, DType, tuple[int, ...], int]] = []
    # Map target_name -> list[(bound_key, slice_start, slice_len)] along part_dims[target_name]
    part_map: dict[str, list[tuple[str, int, int]]] = {}
    seen_storage: set[int] = set()

    for info in slab_infos:
        specs.append(
            (
                info.slab_name,
                DType.UINT8,
                (info.num_experts, info.layout.slab_bytes),
                AYPK_LAYOUT_EXPERT_SLAB,
            )
        )

    for name, param in model.named_parameters():
        if name in slab_owned or id(param) in seen_storage:
            continue
        seen_storage.add(id(param))
        dtype = _TORCH_TO_DTYPE.get(param.dtype)
        if dtype is None:
            raise ModelLoadError(f"cannot pack tensor {name} of unsupported dtype {param.dtype}")
        shape = tuple(int(d) for d in param.shape)
        if name in packed_int4_names:
            layout = AYPK_LAYOUT_PACKED_INT4
        elif ".mlp.experts." in name:
            layout = AYPK_LAYOUT_STACKED_3D
        else:
            layout = AYPK_LAYOUT_ROW_MAJOR
        specs.append((name, dtype, shape, layout))
        stored_parts = model.stored_parts(name)
        pdim = part_dims.get(name, 0)
        if stored_parts:
            cursor = 0
            pieces: list[tuple[str, int, int]] = []
            for p_name, _p_rows in stored_parts:
                if p_name in bound:
                    p_shape = bound[p_name].shape
                    actual = int(p_shape[pdim]) if len(p_shape) > pdim else 1
                    pieces.append((p_name, cursor, actual))
                    cursor += actual
            part_map[name] = pieces
        elif name in bound:
            part_map[name] = [(name, 0, int(shape[pdim]) if len(shape) > pdim else 1)]

    for name, buf in model.named_buffers():
        if not name.endswith(PACKED_BUFFERS) or name in slab_owned or id(buf) in seen_storage:
            continue
        seen_storage.add(id(buf))
        dtype = _TORCH_TO_DTYPE.get(buf.dtype)
        if dtype is None:
            continue
        shape = tuple(int(d) for d in buf.shape)
        specs.append((name, dtype, shape, AYPK_LAYOUT_ROW_MAJOR))
        if name in bound:
            part_map[name] = [(name, 0, int(shape[0]) if shape else 1)]

    seen_names = {entry[0] for entry in specs}
    if not expert_slab:
        for info in model_moe_slab_specs(model):
            if info.layout.format is not ExpertWeightFormat.FP8_BLOCK128:
                continue
            for proj, scale_shape in (
                (
                    "gate_up",
                    (
                        info.num_experts * (2 * info.layout.inner // 128),
                        info.layout.hidden // 128,
                    ),
                ),
                (
                    "down",
                    (
                        info.num_experts * (info.layout.hidden // 128),
                        info.layout.inner // 128,
                    ),
                ),
            ):
                s_name = f"{info.prefix}.experts.{proj}_scale"
                if s_name in seen_names:
                    continue
                p_name = f"{info.prefix}.experts.{proj}_proj"
                pieces: list[tuple[str, int, int]] = []
                parts = model.stored_parts(p_name)
                if parts:
                    row_at = 0
                    for bp_name, _p_rows in parts:
                        bs_name = f"{bp_name}_scale"
                        if bs_name in bound:
                            actual_rows = (
                                int(bound[bs_name].shape[0]) if bound[bs_name].shape else 1
                            )
                            pieces.append((bs_name, row_at, actual_rows))
                            row_at += actual_rows
                elif f"{p_name}_scale" in bound:
                    pieces.append((f"{p_name}_scale", 0, scale_shape[0]))
                elif s_name in bound:
                    pieces.append((s_name, 0, scale_shape[0]))
                if pieces:
                    specs.append((s_name, DType.FP32, scale_shape, AYPK_LAYOUT_ROW_MAJOR))
                    part_map[s_name] = pieces
                    seen_names.add(s_name)

    metadata: dict[str, Any] = {
        "architecture": model.config.architecture,
        "compute_dtype": model.compute_dtype.label,
        "quant_mode": "none",
    }
    if slab_infos:
        metadata["expert_slab_spec"] = build_expert_slab_spec(slab_infos[0].layout)
    if packed_int4_spec is not None:
        metadata["packed_int4_spec"] = packed_int4_spec
    return specs, slab_infos, metadata, part_map, part_dims


def _slab_parts_for_info(
    model: CausalLM,
    info: MoeSlabInfo,
    bound: Mapping[str, TensorRef],
) -> list[tuple[str, int, int, int, int, DType]]:
    """Return ``(bound_name, expert_start, dst_offset_in_e, src_rows, row_bytes, dst_dtype)``."""
    layout = info.layout
    elem_w = (
        1
        if layout.format is ExpertWeightFormat.FP8_BLOCK128
        else (4 if layout.format is ExpertWeightFormat.FP32 else 2)
    )
    dst_w_dtype = (
        DType.FP8_E4M3 if layout.format is ExpertWeightFormat.FP8_BLOCK128 else model.compute_dtype
    )
    gu_name = f"{info.prefix}.experts.gate_up_proj"
    dn_name = f"{info.prefix}.experts.down_proj"
    gu_rows_per_e = 2 * layout.inner
    dn_rows_per_e = layout.hidden
    gu_row_bytes = layout.hidden * elem_w
    dn_row_bytes = layout.inner * elem_w
    entries: list[tuple[str, int, int, int, int, DType]] = []

    def add_proj(pname: str, base_off: int, rows_per_e: int, row_bytes: int, dst_dt: DType) -> None:
        parts = model.stored_parts(pname)
        if parts:
            row_at = 0
            for bp_name, p_rows in parts:
                if bp_name in bound:
                    entries.append(
                        (
                            bp_name,
                            row_at // rows_per_e,
                            base_off + (row_at % rows_per_e) * row_bytes,
                            p_rows,
                            row_bytes,
                            dst_dt,
                        )
                    )
                row_at += p_rows
        elif pname in bound:
            entries.append((pname, 0, base_off, rows_per_e * info.num_experts, row_bytes, dst_dt))

    add_proj(gu_name, layout.gate_up_at, gu_rows_per_e, gu_row_bytes, dst_w_dtype)
    add_proj(dn_name, layout.down_at, dn_rows_per_e, dn_row_bytes, dst_w_dtype)
    if layout.format is ExpertWeightFormat.FP8_BLOCK128:
        gus_name = f"{info.prefix}.experts.gate_up_scale"
        dns_name = f"{info.prefix}.experts.down_scale"
        gus_rows_e = 2 * layout.inner // 128
        dns_rows_e = layout.hidden // 128
        gus_rb = (layout.hidden // 128) * 4
        dns_rb = (layout.inner // 128) * 4
        gu_parts = model.stored_parts(gu_name)
        if gu_parts:
            row_at = 0
            for bp_name, p_rows in gu_parts:
                sname = f"{bp_name}_scale"
                if sname in bound:
                    entries.append(
                        (
                            sname,
                            row_at // gu_rows_per_e,
                            layout.gate_up_scale_at + ((row_at // 128) % gus_rows_e) * gus_rb,
                            p_rows // 128,
                            gus_rb,
                            DType.FP32,
                        )
                    )
                row_at += p_rows
        elif f"{gu_name}_scale" in bound:
            entries.append(
                (
                    f"{gu_name}_scale",
                    0,
                    layout.gate_up_scale_at,
                    gus_rows_e * info.num_experts,
                    gus_rb,
                    DType.FP32,
                )
            )
        elif gus_name in bound:
            entries.append(
                (
                    gus_name,
                    0,
                    layout.gate_up_scale_at,
                    gus_rows_e * info.num_experts,
                    gus_rb,
                    DType.FP32,
                )
            )
        dn_parts = model.stored_parts(dn_name)
        if dn_parts:
            row_at = 0
            for bp_name, p_rows in dn_parts:
                sname = f"{bp_name}_scale"
                if sname in bound:
                    entries.append(
                        (
                            sname,
                            row_at // dn_rows_per_e,
                            layout.down_scale_at + ((row_at // 128) % dns_rows_e) * dns_rb,
                            p_rows // 128,
                            dns_rb,
                            DType.FP32,
                        )
                    )
                row_at += p_rows
        elif f"{dn_name}_scale" in bound:
            entries.append(
                (
                    f"{dn_name}_scale",
                    0,
                    layout.down_scale_at,
                    dns_rows_e * info.num_experts,
                    dns_rb,
                    DType.FP32,
                )
            )
        elif dns_name in bound:
            entries.append(
                (
                    dns_name,
                    0,
                    layout.down_scale_at,
                    dns_rows_e * info.num_experts,
                    dns_rb,
                    DType.FP32,
                )
            )
    return entries


def _write_header_and_dir(
    fd: int,
    *,
    planned: list[_PlannedEntry],
    crcs: Mapping[str, int],
    meta_bytes: bytes,
    str_pool: bytearray,
    table_offset: int,
    data_offset: int,
    source_sha256: bytes,
    alignment: int,
    fsync: bool,
) -> None:
    header = _HEADER_STRUCT.pack(
        AYPK_MAGIC,
        AYPK_VERSION,
        1,
        alignment,
        len(planned),
        len(meta_bytes),
        table_offset,
        data_offset,
        source_sha256,
    )
    _pwrite_all(fd, memoryview(header), 0)
    _pwrite_all(fd, memoryview(meta_bytes), _HEADER_STRUCT.size)
    dir_blob = _pack_directory(planned, crcs)
    _pwrite_all(fd, memoryview(dir_blob), table_offset)
    _pwrite_all(fd, memoryview(str_pool), table_offset + len(dir_blob))
    if fsync:
        os.fsync(fd)


def start_aypk_build(
    source_dir: str | Path,
    output_path: str | Path | None = None,
    *,
    compute_dtype: DType = DType.BF16,
    fsync: bool = True,
    expert_slab: bool = True,
    offload_experts: bool | None = None,
) -> AypkBuildHandle:
    """Launch a standalone streaming ``AYPK01`` build using ``meta`` model only (<= 2 GiB RAM)."""
    from ayaka.model_loader import loader
    from ayaka.model_loader.packer import PackReport, aypk_cache_path, pack_quant_tag

    src_path = Path(source_dir)
    quant, is_moe = loader.stored_quant_format(src_path)
    if offload_experts is None:
        offload_experts = is_moe and quant is not None and quant.producer == "fp8"
    tag = pack_quant_tag(quant, offload_experts=offload_experts)
    default_path, sha = aypk_cache_path(src_path, compute_dtype=compute_dtype, quant_tag=tag)
    dest = Path(output_path) if output_path is not None else default_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.parent / f".{dest.name}.{uuid.uuid4().hex}.part"

    from ayaka.configs.device import DeviceConfig

    _, model = loader.describe_model(
        _source_cfg(src_path), DeviceConfig(device="cpu", dtype=compute_dtype)
    )
    bound, manifest = loader._bind(model, src_path)  # pyright: ignore[reportPrivateUsage]
    specs, slab_infos, metadata, part_map, part_dims = _build_entries_for_model(
        model, bound, expert_slab=expert_slab
    )
    planned, str_pool, meta_bytes, table_offset, data_offset, total_size = _plan_container(
        specs, metadata=metadata
    )
    cancel_event = threading.Event()
    control = _BuildControl(
        source_dir=src_path,
        output_path=dest,
        source_sha256=sha,
        tmp_path=tmp_path,
        tensors_total=len(planned),
        bytes_total=total_size,
        cancel_event=cancel_event,
    )
    handle = AypkBuildHandle(control)
    by_name = {entry.name: entry for entry in planned}
    slab_by_name = {info.slab_name: info for info in slab_infos}

    def run() -> None:
        started = time.monotonic()
        crcs: dict[str, int] = {}
        try:
            with contextlib.ExitStack() as stack:
                fd = os.open(
                    tmp_path,
                    os.O_RDWR | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0),
                    0o644,
                )
                stack.callback(os.close, fd)
                _preallocate_file(fd, total_size)
                write_window = _StreamingWriteWindow(fd)
                sizes: dict[Path, int] = {}
                shards: dict[Path, ShardFile] = {}
                for ref in bound.values():
                    if ref.path not in shards:
                        with manifest.open_file(ref.path) as hdr:
                            sizes[ref.path] = hdr.size
                        shards[ref.path] = stack.enter_context(
                            ShardFile(ref.path, size=sizes[ref.path])
                        )

                # Reuse ONE [E, slab_bytes] layer buffer across all MoE layers.
                reusable_slab: torch.Tensor | None = None
                reusable_np: Any = None
                if slab_infos:
                    max_e = max(i.num_experts for i in slab_infos)
                    max_sb = max(i.layout.slab_bytes for i in slab_infos)
                    reusable_slab = torch.zeros((max_e, max_sb), dtype=torch.uint8)
                    reusable_np = reusable_slab.numpy()

                io_workers = min(8, os.cpu_count() or 1)
                tls = threading.local()
                io_pool = (
                    stack.enter_context(
                        ThreadPoolExecutor(
                            max_workers=io_workers, thread_name_prefix="ayaka-pack-io"
                        )
                    )
                    if slab_infos and io_workers > 1
                    else None
                )

                for entry in planned:
                    if cancel_event.is_set():
                        raise CancelledError(f"AYPK build for {dest} was cancelled")
                    if entry.nbytes == 0:
                        crcs[entry.name] = 0
                        control.record_progress(0)
                        continue
                    if entry.name in slab_by_name:
                        if reusable_slab is None or reusable_np is None:
                            raise ModelLoadError("missing reusable MoE slab buffer")
                        info = slab_by_name[entry.name]
                        layer_slab = reusable_slab[: info.num_experts, : info.layout.slab_bytes]
                        layer_slab.zero_()
                        layer_np = reusable_np[: info.num_experts, : info.layout.slab_bytes]
                        s_parts = _slab_parts_for_info(model, info, bound)
                        s_parts.sort(key=lambda item: (bound[item[0]].path, bound[item[0]].offset))

                        def load_part(
                            part: tuple[str, int, int, int, int, DType],
                            *,
                            _info: MoeSlabInfo = info,
                            _layer_np: Any = layer_np,
                        ) -> None:
                            if cancel_event.is_set():
                                raise CancelledError(f"AYPK build for {dest} was cancelled")
                            bp_name, e_start, dst_off_in_e, n_rows, row_bytes, dst_dt = part
                            ref = bound[bp_name]
                            scratch: bytearray | None = getattr(tls, "buf", None)
                            if scratch is None or len(scratch) < ref.nbytes:
                                scratch = bytearray(ref.nbytes)
                                tls.buf = scratch
                            src_mv = memoryview(scratch)[: ref.nbytes]
                            shards[ref.path].read_into(src_mv, ref.offset)
                            if ref.dtype is dst_dt:
                                is_stacked = len(ref.shape) == 3
                                r_per_e = n_rows // _info.num_experts if is_stacked else n_rows
                                if is_stacked:
                                    e_bytes = r_per_e * row_bytes
                                    for e_idx in range(_info.num_experts):
                                        _layer_np[e_idx, dst_off_in_e : dst_off_in_e + e_bytes] = (
                                            np.frombuffer(
                                                src_mv[e_idx * e_bytes : (e_idx + 1) * e_bytes],
                                                dtype=np.uint8,
                                            )
                                        )
                                else:
                                    _layer_np[
                                        e_start, dst_off_in_e : dst_off_in_e + len(src_mv)
                                    ] = np.frombuffer(src_mv, dtype=np.uint8)
                            else:
                                converted = _convert_to_bytes(src_mv, ref.dtype, dst_dt, ref.shape)
                                is_stacked = len(ref.shape) == 3
                                if is_stacked:
                                    e_bytes = len(converted) // _info.num_experts
                                    for e_idx in range(_info.num_experts):
                                        _layer_np[e_idx, dst_off_in_e : dst_off_in_e + e_bytes] = (
                                            np.frombuffer(
                                                converted[e_idx * e_bytes : (e_idx + 1) * e_bytes],
                                                dtype=np.uint8,
                                            )
                                        )
                                else:
                                    _layer_np[
                                        e_start, dst_off_in_e : dst_off_in_e + len(converted)
                                    ] = np.frombuffer(converted, dtype=np.uint8)

                        if io_pool is not None and len(s_parts) > 1:
                            for fut in [io_pool.submit(load_part, part) for part in s_parts]:
                                fut.result()
                        else:
                            for part in s_parts:
                                load_part(part)
                        _zero_slab_padding(layer_slab, info.layout)
                        view = memoryview(layer_np)
                        _pwrite_all(
                            fd,
                            view,
                            entry.offset,
                            cancel_event=cancel_event,
                            write_gate=control.write_gate,
                            window=write_window,
                        )
                        crcs[entry.name] = zlib.crc32(view) & 0xFFFFFFFF
                        control.record_progress(entry.nbytes)
                        continue

                    pieces = part_map.get(entry.name, [])
                    if not pieces:
                        crcs[entry.name] = 0
                        control.record_progress(0)
                        continue
                    row_bytes = (
                        entry.nbytes // entry.shape[0]
                        if entry.shape and entry.shape[0] > 0
                        else entry.nbytes
                    )
                    if len(pieces) == 1 and pieces[0][1] == 0:
                        bp_name = pieces[0][0]
                        ref = bound[bp_name]
                        raw_buf = bytearray(ref.nbytes)
                        shards[ref.path].read_into(memoryview(raw_buf), ref.offset)
                        if ref.dtype is entry.dtype and not model._is_stored_transposed(bp_name):  # pyright: ignore[reportPrivateUsage]
                            payload_mv = memoryview(raw_buf)
                            _pwrite_all(fd, payload_mv, entry.offset)
                            crcs[entry.name] = zlib.crc32(payload_mv) & 0xFFFFFFFF
                        else:
                            t_src = torch.frombuffer(
                                raw_buf, dtype=cast("torch.dtype", ref.dtype.torch_dtype)
                            ).reshape(ref.shape)
                            if model._is_stored_transposed(bp_name):  # pyright: ignore[reportPrivateUsage]
                                t_src = t_src.t()
                            t_dst = t_src.to(
                                dtype=cast("torch.dtype", entry.dtype.torch_dtype)
                            ).contiguous()
                            payload_mv = memoryview(t_dst.reshape(-1).view(torch.uint8).numpy())
                            _pwrite_all(fd, payload_mv, entry.offset)
                            crcs[entry.name] = zlib.crc32(payload_mv) & 0xFFFFFFFF
                        control.record_progress(entry.nbytes)
                    elif part_dims.get(entry.name, 0) == 1:
                        dst_t = torch.empty(
                            entry.shape, dtype=cast("torch.dtype", entry.dtype.torch_dtype)
                        )
                        for bp_name, col_start, col_count in pieces:
                            ref = bound[bp_name]
                            raw_buf = bytearray(ref.nbytes)
                            shards[ref.path].read_into(memoryview(raw_buf), ref.offset)
                            t_src = torch.frombuffer(
                                raw_buf, dtype=cast("torch.dtype", ref.dtype.torch_dtype)
                            ).reshape(ref.shape)
                            dst_t[:, col_start : col_start + col_count].copy_(t_src)
                        payload_mv = memoryview(dst_t.reshape(-1).view(torch.uint8).numpy())
                        _pwrite_all(fd, payload_mv, entry.offset)
                        crcs[entry.name] = zlib.crc32(payload_mv) & 0xFFFFFFFF
                        control.record_progress(entry.nbytes)
                    else:
                        assembled = bytearray(entry.nbytes)
                        asm_mv = memoryview(assembled)
                        for bp_name, row_start, _row_count in pieces:
                            ref = bound[bp_name]
                            raw_buf = bytearray(ref.nbytes)
                            shards[ref.path].read_into(memoryview(raw_buf), ref.offset)
                            converted = _convert_to_bytes(
                                memoryview(raw_buf), ref.dtype, entry.dtype, ref.shape
                            )
                            dst_pos = row_start * row_bytes
                            asm_mv[dst_pos : dst_pos + len(converted)] = converted
                        _pwrite_all(fd, asm_mv, entry.offset)
                        crcs[entry.name] = zlib.crc32(asm_mv) & 0xFFFFFFFF
                        control.record_progress(entry.nbytes)

                if cancel_event.is_set():
                    raise CancelledError(f"AYPK build for {dest} was cancelled")
                write_window.flush()
                _write_header_and_dir(
                    fd,
                    planned=planned,
                    crcs=crcs,
                    meta_bytes=meta_bytes,
                    str_pool=str_pool,
                    table_offset=table_offset,
                    data_offset=data_offset,
                    source_sha256=sha,
                    alignment=AYPK_ALIGNMENT,
                    fsync=fsync,
                )
            tmp_path.replace(dest)
            elapsed = time.monotonic() - started
            logger.info(
                "stream-packed %s -> %s (%d entries, %d bytes) in %.2fs",
                src_path,
                dest,
                len(planned),
                total_size,
                elapsed,
            )
            control.finish(
                PackReport(
                    source_dir=src_path,
                    output_path=dest,
                    source_sha256_hex=sha.hex(),
                    tensor_count=len(by_name),
                    total_bytes=total_size,
                    elapsed_seconds=elapsed,
                    quant_mode="none",
                )
            )
        except BaseException as exc:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            control.fail(exc)

    thread = threading.Thread(target=run, name="ayaka-aypk-build", daemon=True)
    control.attach_thread(thread)
    return handle


def _source_cfg(src_path: Path) -> Any:
    from ayaka.configs.model_source import ModelSourceConfig

    return ModelSourceConfig(str(src_path), offline=True, pack_cache="off")


class TeePackWriter:
    """Asynchronous Tee-Pack writer fed directly from arriving stripes and CPU ``host_slab``s.

    Never performs extra disk reads or GPU D2H copies. Uses a bounded queue so temporary memory
    stays capped while the model finishes initializing and serving requests.

    Raises:
        UnsupportedFeatureError: If the model expands its experts (:func:`expands_experts`): what
            is left in memory cannot be written back as the 8 bits and scales it was.
    """

    def __init__(
        self,
        model: CausalLM,
        bound: Mapping[str, TensorRef],
        *,
        source_dir: Path,
        output_path: Path,
        source_sha256: bytes,
        fsync: bool = False,
        expert_slab: bool = True,
    ) -> None:
        from ayaka.layers.ffn.moe import MoEBlock

        blocks = [module for module in model.modules() if isinstance(module, MoEBlock)]
        for block, info in zip(blocks, model_moe_slab_specs(model), strict=False):
            if expands_experts(block.experts, info.layout):
                raise UnsupportedFeatureError(
                    "8-bit experts that are held in the compute dtype cannot be packed from memory",
                    context={"features": ("pack_cache",)},
                )
        self._model = model
        self._bound = bound
        self._output_path = output_path
        self._source_dir = source_dir
        self._source_sha256 = source_sha256
        self._fsync = fsync
        self._tmp_path = output_path.parent / f".{output_path.name}.{uuid.uuid4().hex}.part"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        specs, slab_infos, metadata, part_map, part_dims = _build_entries_for_model(
            model, bound, expert_slab=expert_slab
        )
        (
            self._planned,
            self._str_pool,
            self._meta_bytes,
            self._table_offset,
            self._data_offset,
            self._total_size,
        ) = _plan_container(specs, metadata=metadata)
        self._by_name = {e.name: e for e in self._planned}
        self._slab_infos = slab_infos
        self._slab_by_layer = {info.layer_idx: info for info in slab_infos}
        self._part_map = part_map
        self._part_dims = part_dims
        # Map bound_name -> (entry_name, dst_byte_offset_in_entry, row_bytes, num_parts)
        self._bound_dest: dict[str, tuple[str, int, int, int]] = {}
        self._expected_parts: dict[str, int] = {}
        for entry in self._planned:
            pieces = part_map.get(entry.name, [])
            if not pieces:
                continue
            # Dim-1 fused entries (AWQ/GPTQ qkv/gate_up) are assembled via finalize_from_model.
            if part_dims.get(entry.name, 0) != 0 and len(pieces) > 1:
                continue
            row_bytes = (
                entry.nbytes // entry.shape[0]
                if entry.shape and entry.shape[0] > 0
                else entry.nbytes
            )
            self._expected_parts[entry.name] = len(pieces)
            for bp_name, row_start, _row_count in pieces:
                self._bound_dest[bp_name] = (
                    entry.name,
                    row_start * row_bytes,
                    row_bytes,
                    len(pieces),
                )
        self._cancel = threading.Event()
        self._stream_done = threading.Event()
        self._submitted_parts: set[str] = set()
        self._written_bytes: dict[str, int] = {}
        self._submitted_lock = threading.Lock()
        self._deferred_slabs: list[tuple[MoeSlabInfo, torch.Tensor]] = []
        self._deferred_tensors: list[tuple[str, bytes]] = []
        self._queue: queue.Queue[tuple[str, int, bytes | memoryview] | None] = queue.Queue(
            maxsize=_TEE_QUEUE_DEPTH
        )
        self._fd = os.open(
            self._tmp_path,
            os.O_RDWR | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0),
            0o644,
        )
        _preallocate_file(self._fd, self._total_size)
        self._write_window = _StreamingWriteWindow(self._fd)
        self._control = _BuildControl(
            source_dir=source_dir,
            output_path=output_path,
            source_sha256=source_sha256,
            tmp_path=self._tmp_path,
            tensors_total=len(self._planned),
            bytes_total=self._total_size,
            cancel_event=self._cancel,
        )
        self._write_gate = self._control.write_gate
        self.handle = AypkBuildHandle(self._control)
        self._started = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="ayaka-tee-pack", daemon=True)
        self._control.attach_thread(self._thread)

    def accepts(self, bound_name: str, *, is_whole: bool = True) -> bool:
        """Whether ``bound_name`` can be teed directly from the stripe ring buffer."""
        dest = self._bound_dest.get(bound_name)
        if dest is None or self._model._is_stored_transposed(bound_name):  # pyright: ignore[reportPrivateUsage]
            return False
        if is_whole:
            return True
        entry = self._by_name[dest[0]]
        return self._bound[bound_name].dtype is entry.dtype

    def submit_piece(
        self,
        bound_name: str,
        src_dtype: DType,
        raw: memoryview,
        *,
        piece_start: int = 0,
        is_whole: bool = True,
    ) -> None:
        """Enqueue one whole or row-sliced non-expert piece straight from the ring buffer."""
        dest = self._bound_dest.get(bound_name)
        if dest is None or self._cancel.is_set():
            return
        entry_name, rel_off, _row_bytes, _parts = dest
        entry = self._by_name[entry_name]
        if self._model._is_stored_transposed(bound_name):  # pyright: ignore[reportPrivateUsage]
            return
        if is_whole:
            ref = self._bound[bound_name]
            payload = _convert_to_bytes(raw, src_dtype, entry.dtype, ref.shape)
            write_rel = rel_off
        else:
            if src_dtype is not entry.dtype:
                return
            payload = bytes(raw)
            write_rel = rel_off + piece_start
        with self._submitted_lock:
            if is_whole:
                self._submitted_parts.add(bound_name)
            self._written_bytes[entry_name] = self._written_bytes.get(entry_name, 0) + len(payload)
        self._enqueue((entry_name, write_rel, payload))

    def submit_layer_slab(self, layer_idx: int, slab: torch.Tensor) -> None:
        """Queue one MoE layer's contiguous CPU ``host_slab`` (0 extra reads, 0 D2H)."""
        info = self._slab_by_layer.get(layer_idx)
        if info is None or self._cancel.is_set():
            return
        host_slab = (
            slab.detach().cpu().contiguous()
            if slab.is_cuda or not slab.is_contiguous()
            else slab.detach()
        )
        self._deferred_slabs.append((info, host_slab))

    def finalize_from_model(self, model: CausalLM) -> AypkBuildHandle:
        """Hand remaining CPU slabs/tensors to the background writer without blocking load."""
        from ayaka.layers.ffn.moe import MoEBlock

        if self._slab_infos:
            blocks = [m for m in model.modules() if isinstance(m, MoEBlock)]
            for idx, info in enumerate(self._slab_infos):
                block = blocks[idx]
                if block.experts.host_slab is not None:
                    self.submit_layer_slab(info.layer_idx, block.experts.host_slab)
                else:
                    slab = torch.zeros(
                        (info.num_experts, info.layout.slab_bytes), dtype=torch.uint8
                    )
                    from ayaka.memory.expert_pool import expert_slab_views

                    gu_v, dn_v, gus_v, dns_v, _, _ = expert_slab_views(
                        slab, info.num_experts, info.layout
                    )
                    gu_t, dn_t = block.experts.stacked()
                    gu_v.copy_(gu_t.detach().cpu())
                    dn_v.copy_(dn_t.detach().cpu())
                    scales = block.expert_scales()
                    if scales is not None and gus_v is not None and dns_v is not None:
                        gus_v.copy_(scales[0].detach().cpu())
                        dns_v.copy_(scales[1].detach().cpu())
                    self._deferred_slabs.append((info, slab))
        # Hand off any transposed or buffer entries that were not teed during streaming.
        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())
        with self._submitted_lock:
            submitted = set(self._submitted_parts)
            written_bytes = dict(self._written_bytes)
        for entry in self._planned:
            if entry.name.endswith(EXPERT_SLAB_SUFFIX):
                continue
            pieces = self._part_map.get(entry.name, [])
            already_teed = (bool(pieces) and all(p[0] in submitted for p in pieces)) or (
                entry.nbytes > 0 and written_bytes.get(entry.name, 0) >= entry.nbytes
            )
            if already_teed:
                continue
            tensor = params.get(entry.name)
            if tensor is None:
                tensor = buffers.get(entry.name)
            if tensor is None or entry.nbytes == 0:
                continue
            host = tensor.detach().cpu().contiguous()
            self._deferred_tensors.append(
                (entry.name, bytes(memoryview(host.reshape(-1).view(torch.uint8).numpy())))
            )
        self._stream_done.set()
        with contextlib.suppress(queue.Full):
            self._queue.put_nowait(None)
        return self.handle

    def abort(self) -> None:
        """Cancel the background writer and delete the temporary ``.part`` file."""
        self._cancel.set()
        self._write_gate.set()
        self._stream_done.set()
        with contextlib.suppress(queue.Full):
            self._queue.put_nowait(None)

    def _enqueue(self, item: tuple[str, int, bytes | memoryview]) -> None:
        while not self._cancel.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _crc_from_fd(self, offset: int, nbytes: int) -> int:
        chunk_bytes = 8 * 2**20
        crc = 0
        pos = 0
        while pos < nbytes:
            take = min(chunk_bytes, nbytes - pos)
            block = _pread(self._fd, take, offset + pos)
            if block is None:
                os.lseek(self._fd, offset + pos, os.SEEK_SET)
                block = os.read(self._fd, take)
            if not block:
                raise OSError(f"short read while computing CRC32 at offset {offset + pos}")
            crc = zlib.crc32(block, crc)
            pos += len(block)
        return crc & 0xFFFFFFFF

    def _run(self) -> None:
        from ayaka.model_loader.packer import PackReport

        crcs: dict[str, int] = {}
        crc_cursor: dict[str, tuple[int, int]] = {}
        need_fd_crc: set[str] = set()
        try:
            while True:
                if self._cancel.is_set():
                    raise CancelledError(f"Tee-Pack for {self._output_path} was cancelled")
                try:
                    item = self._queue.get(timeout=0.05)
                except queue.Empty:
                    if self._stream_done.is_set():
                        break
                    continue
                if item is None:
                    if self._stream_done.is_set() and self._queue.empty():
                        break
                    continue
                name, rel_off, data = item
                entry = self._by_name[name]
                mv = data if isinstance(data, memoryview) else memoryview(data)
                _pwrite_all(
                    self._fd,
                    mv,
                    entry.offset + rel_off,
                    cancel_event=self._cancel,
                    write_gate=self._write_gate,
                    window=self._write_window,
                )
                if len(mv) == entry.nbytes and rel_off == 0:
                    crcs[name] = zlib.crc32(mv) & 0xFFFFFFFF
                    self._control.record_progress(entry.nbytes)
                elif name not in need_fd_crc:
                    cur_off, cur_crc = crc_cursor.get(name, (0, 0))
                    if rel_off == cur_off:
                        next_off = cur_off + len(mv)
                        next_crc = zlib.crc32(mv, cur_crc) & 0xFFFFFFFF
                        if next_off == entry.nbytes:
                            crcs[name] = next_crc
                            crc_cursor.pop(name, None)
                            self._control.record_progress(entry.nbytes)
                        else:
                            crc_cursor[name] = (next_off, next_crc)
                    else:
                        crc_cursor.pop(name, None)
                        need_fd_crc.add(name)

            for info, slab in self._deferred_slabs:
                self._write_gate.wait()
                if self._cancel.is_set():
                    raise CancelledError(f"Tee-Pack for {self._output_path} was cancelled")
                entry = self._by_name[info.slab_name]
                _zero_slab_padding(slab, info.layout)
                mv = memoryview(slab.reshape(-1).numpy())
                _pwrite_all(
                    self._fd,
                    mv,
                    entry.offset,
                    cancel_event=self._cancel,
                    write_gate=self._write_gate,
                    window=self._write_window,
                )
                crcs[info.slab_name] = zlib.crc32(mv) & 0xFFFFFFFF
                self._control.record_progress(entry.nbytes)
            self._deferred_slabs.clear()

            for name, raw_bytes in self._deferred_tensors:
                self._write_gate.wait()
                if self._cancel.is_set():
                    raise CancelledError(f"Tee-Pack for {self._output_path} was cancelled")
                entry = self._by_name[name]
                mv = memoryview(raw_bytes)
                _pwrite_all(
                    self._fd,
                    mv,
                    entry.offset,
                    cancel_event=self._cancel,
                    write_gate=self._write_gate,
                    window=self._write_window,
                )
                crcs[name] = zlib.crc32(mv) & 0xFFFFFFFF
                self._control.record_progress(entry.nbytes)
            self._deferred_tensors.clear()

            for name in sorted(need_fd_crc | set(crc_cursor)):
                self._write_gate.wait()
                if self._cancel.is_set():
                    raise CancelledError(f"Tee-Pack for {self._output_path} was cancelled")
                if name in crcs:
                    continue
                entry = self._by_name[name]
                crcs[name] = self._crc_from_fd(entry.offset, entry.nbytes)
                self._control.record_progress(entry.nbytes)

            if self._cancel.is_set():
                raise CancelledError(f"Tee-Pack for {self._output_path} was cancelled")
            for entry in self._planned:
                if entry.nbytes == 0:
                    crcs.setdefault(entry.name, 0)
            self._write_window.flush()
            _write_header_and_dir(
                self._fd,
                planned=self._planned,
                crcs=crcs,
                meta_bytes=self._meta_bytes,
                str_pool=self._str_pool,
                table_offset=self._table_offset,
                data_offset=self._data_offset,
                source_sha256=self._source_sha256,
                alignment=AYPK_ALIGNMENT,
                fsync=self._fsync,
            )
            os.close(self._fd)
            self._fd = -1
            self._tmp_path.replace(self._output_path)
            elapsed = time.monotonic() - self._started
            self._control.finish(
                PackReport(
                    source_dir=self._source_dir,
                    output_path=self._output_path,
                    source_sha256_hex=self._source_sha256.hex(),
                    tensor_count=len(self._planned),
                    total_bytes=self._total_size,
                    elapsed_seconds=elapsed,
                    quant_mode="none",
                )
            )
        except BaseException as exc:
            self._cancel.set()
            self._write_gate.set()
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            if self._fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(self._fd)
                self._fd = -1
            with contextlib.suppress(OSError):
                self._tmp_path.unlink(missing_ok=True)
            self._control.fail(exc)
