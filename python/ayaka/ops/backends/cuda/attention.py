"""Cross-platform fused CUDA Attention ops implementing :class:`ayaka.ops.attention.AttentionOps`.

Serves ``PREFILL``, ``DECODE`` (with Split-KV FlashDecoding), ``VERIFY``, and
``MIXED`` steps on both Windows and Linux NVIDIA GPUs, supporting GQA, NHD/HND
layouts, raw & FP8 E4M3FN KV caches, sliding windows, attention sinks, and
full CUDA Graph capture/replay with zero host synchronization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

import torch

from ayaka.core.errors import BackendError
from ayaka.core.types import ForwardMode
from ayaka.ops.attention import AttentionMetadata
from ayaka.ops.backends.cuda.kernels import (
    build_decode_metadata_gpu,
    paged_decode_splitkv,
    paged_ragged_attention,
)
from ayaka.ops.backends.torch._checks import (
    require_compute_dtype,
    require_index_tensor,
    require_like,
)
from ayaka.ops.backends.torch.kvcache import require_buffers
from ayaka.ops.kvcache import FP8_E4M3_CODEC, RAW_CODEC

if TYPE_CHECKING:
    from ayaka.ops.kvcache import KVBuffers

__all__ = [
    "CudaAttentionPlan",
    "CudaDecodeGraphPlan",
    "CudaRaggedGraphPlan",
    "attend",
    "choose_num_splits",
    "graph_metadata",
    "mixed_graph_metadata",
    "plan",
    "update_graph_metadata",
    "update_mixed_graph_metadata",
    "update_verify_graph_metadata",
    "verify_graph_metadata",
]

_SUPPORTED_HEAD_DIMS: Final[frozenset[int]] = frozenset({64, 128, 192, 256})
_MAX_SPLITS: Final[int] = 8


@dataclass(frozen=True, slots=True)
class CudaAttentionPlan:
    """Lightweight marker for eager CUDA attention steps."""

    num_splits: int


@dataclass(frozen=True, slots=True, eq=False)
class CudaDecodeGraphPlan:
    """Host staging + fixed Split-KV workspace for CUDA-Graph decode buckets."""

    kv_lengths_host: torch.Tensor
    block_table_host: torch.Tensor
    num_splits: int


@dataclass(frozen=True, slots=True, eq=False)
class CudaRaggedGraphPlan:
    """Host staging for CUDA-Graph ``VERIFY`` or ``MIXED`` buckets."""

    rows_per_request: torch.Tensor
    request_of_row: torch.Tensor
    positions: torch.Tensor
    slot_mapping: torch.Tensor
    kv_lengths: torch.Tensor
    block_table: torch.Tensor


# Reusable Split-KV partial scratchpads keyed by (device_idx, batch, heads, dim, splits)
# so CUDA-Graph captures bind stable addresses with zero per-step allocation.
_splitkv_cache: dict[
    tuple[int, int, int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def choose_num_splits(batch: int, num_heads: int, *, device: torch.device) -> int:
    """Choose Split-KV factor balancing SM occupancy on the active CUDA GPU."""
    if batch <= 0 or num_heads <= 0:
        return 1
    if device.type == "cuda":
        get_props = cast("object", torch.cuda.get_device_properties)  # pyright: ignore[reportUnknownMemberType]
        props = cast("object", get_props(device))  # type: ignore[operator]
        sm_count = int(cast("int", getattr(props, "multi_processor_count", 16)))
    else:
        sm_count = 16
    target_ctas = sm_count * 4
    active_ctas = batch * num_heads
    if active_ctas >= target_ctas:
        return 1
    splits = (target_ctas + active_ctas - 1) // active_ctas
    return max(1, min(splits, _MAX_SPLITS))


def _splitkv_workspace(
    device: torch.device, batch: int, num_heads: int, head_dim: int, num_splits: int
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if num_splits <= 1:
        return None, None, None
    key = (int(device.index or 0), batch, num_heads, head_dim, num_splits)
    cached = _splitkv_cache.get(key)
    if cached is None:
        po = torch.empty(
            (batch, num_heads, num_splits, head_dim), dtype=torch.float32, device=device
        )
        pm = torch.empty((batch, num_heads, num_splits), dtype=torch.float32, device=device)
        pl = torch.empty((batch, num_heads, num_splits), dtype=torch.float32, device=device)
        cached = (po, pm, pl)
        _splitkv_cache[key] = cached
    return cached


def plan(
    mode: ForwardMode,
    rows_per_request: torch.Tensor,
    kv_lengths: torch.Tensor,
    block_rows: torch.Tensor,
    block_size: int,
) -> AttentionMetadata:
    """Build step attention metadata on GPU without Python row loops."""
    op = "cuda.attention.plan"
    require_index_tensor(op, "rows_per_request", rows_per_request, ndim=1)
    require_index_tensor(op, "kv_lengths", kv_lengths, ndim=1)
    require_index_tensor(op, "block_rows", block_rows, ndim=2)
    batch = int(rows_per_request.shape[0])
    if kv_lengths.shape[0] != batch or block_rows.shape[0] != batch:
        raise BackendError(f"{op}: mismatched batch sizes across step tensors", context={"op": op})
    if block_size < 1:
        raise BackendError(f"{op}: block_size must be positive, got {block_size}")

    device = rows_per_request.device
    rows64 = rows_per_request.to(torch.int64)
    lengths64 = kv_lengths.to(torch.int64)
    table32 = block_rows.to(torch.int32).contiguous()

    if mode is ForwardMode.DECODE and device.type == "cuda":
        kv_len32 = kv_lengths.to(torch.int32).contiguous()
        positions = torch.empty((batch,), dtype=torch.int32, device=device)
        slots = torch.empty((batch,), dtype=torch.int64, device=device)
        build_decode_metadata_gpu(kv_len32, table32, positions, slots, block_size=block_size)
        return AttentionMetadata(
            mode=mode,
            block_size=block_size,
            rows_per_request=rows64.to(torch.int32),
            request_of_row=torch.arange(batch, dtype=torch.int32, device=device),
            positions=positions,
            slot_mapping=slots,
            kv_lengths=kv_len32,
            block_table=table32,
            plan=CudaAttentionPlan(num_splits=0),
        )

    total_rows = int(rows64.sum().item())
    if mode is ForwardMode.IDLE and total_rows > 0:
        raise BackendError(f"{op}: IDLE step cannot have {total_rows} rows", context={"op": op})

    req_of_row = torch.repeat_interleave(torch.arange(batch, device=device), rows64)
    first_row = torch.cumsum(rows64, dim=0) - rows64
    within = torch.arange(total_rows, device=device) - first_row[req_of_row]
    row_len = lengths64[req_of_row]
    is_padding = row_len == 0
    positions = torch.where(is_padding, 0, row_len - rows64[req_of_row] + within)
    block = table32.long()[req_of_row, positions // block_size]
    slots = torch.where(is_padding, 0, block * block_size + positions % block_size)

    return AttentionMetadata(
        mode=mode,
        block_size=block_size,
        rows_per_request=rows64.to(torch.int32),
        request_of_row=req_of_row.to(torch.int32),
        positions=positions.to(torch.int32),
        slot_mapping=slots,
        kv_lengths=lengths64.to(torch.int32),
        block_table=table32,
        plan=CudaAttentionPlan(num_splits=1),
    )


def attend(
    q: torch.Tensor,
    buffers: KVBuffers,
    meta: AttentionMetadata,
    out: torch.Tensor,
    *,
    scale: float,
    window: int | None = None,
    sinks: torch.Tensor | None = None,
) -> None:
    """Run fused CUDA attention for ``DECODE``, ``PREFILL``, ``VERIFY``, and ``MIXED``."""
    op = "cuda.attention.attend"
    require_buffers(op, buffers)
    if not isinstance(meta.block_table, torch.Tensor):
        raise BackendError(f"{op}: meta.block_table must be a Tensor", context={"op": op})
    if meta.block_size != buffers.block_size:
        raise BackendError(
            f"{op}: step block_size {meta.block_size} != cache block_size {buffers.block_size}",
            context={"op": op},
        )
    if buffers.head_dim not in _SUPPORTED_HEAD_DIMS:
        raise BackendError(
            f"{op}: head_dim {buffers.head_dim} not in {sorted(_SUPPORTED_HEAD_DIMS)}",
            context={"op": op},
        )

    heads = q.shape[1] if q.ndim == 3 else 0
    if buffers.codec == RAW_CODEC:
        require_like(
            op, "q", q, (meta.request_of_row.shape[0], heads, buffers.head_dim), buffers.k.dtype
        )
    else:
        require_compute_dtype(op, "q", q)
        require_like(op, "q", q, (meta.request_of_row.shape[0], heads, buffers.head_dim), q.dtype)
    require_like(op, "out", out, q.shape, q.dtype)
    if heads == 0 or heads % buffers.num_kv_heads:
        raise BackendError(f"{op}: invalid GQA head ratio {heads}/{buffers.num_kv_heads}")
    if window is not None and window < 1:
        raise BackendError(f"{op}: window must be positive, got {window}")

    sinks_f32: torch.Tensor | None = None
    if sinks is not None:
        require_like(op, "sinks", sinks, (heads,), sinks.dtype)
        sinks_f32 = (
            sinks.float().contiguous() if sinks.dtype != torch.float32 else sinks.contiguous()
        )

    is_fp8 = buffers.codec == FP8_E4M3_CODEC
    q_c = q.contiguous()
    bt = meta.block_table
    kv_lens = meta.kv_lengths

    if meta.mode is ForwardMode.DECODE:
        batch = int(q_c.shape[0])
        if isinstance(meta.plan, CudaDecodeGraphPlan) or (
            isinstance(meta.plan, CudaAttentionPlan) and meta.plan.num_splits > 0
        ):
            splits = meta.plan.num_splits
        else:
            splits = choose_num_splits(batch, heads, device=q_c.device)
        po, pm, pl = _splitkv_workspace(q_c.device, batch, heads, buffers.head_dim, splits)
        paged_decode_splitkv(
            q_c,
            buffers.k,
            buffers.v,
            bt,
            kv_lens,
            out,
            block_size=buffers.block_size,
            layout=buffers.layout,
            is_fp8=is_fp8,
            scale=scale,
            k_scale=buffers.k_scale,
            v_scale=buffers.v_scale,
            window=window,
            sinks=sinks_f32,
            num_splits=splits,
            partial_o=po,
            partial_m=pm,
            partial_l=pl,
        )
        return

    paged_ragged_attention(
        q_c,
        buffers.k,
        buffers.v,
        bt,
        kv_lens,
        meta.request_of_row,
        meta.positions,
        out,
        block_size=buffers.block_size,
        layout=buffers.layout,
        is_fp8=is_fp8,
        scale=scale,
        k_scale=buffers.k_scale,
        v_scale=buffers.v_scale,
        window=window,
        sinks=sinks_f32,
    )


def graph_metadata(
    num_requests: int,
    max_blocks: int,
    block_size: int,
    device: torch.device,
    *,
    num_splits: int = 4,
) -> AttentionMetadata:
    """Allocate fixed decode graph metadata; slot_mapping & positions are built on GPU."""
    if num_requests < 1 or max_blocks < 1 or block_size < 1:
        raise BackendError("cuda.attention.graph_metadata: dimensions must be positive")
    target = torch.device(device)
    pinned = target.type == "cuda"
    staging = CudaDecodeGraphPlan(
        kv_lengths_host=torch.zeros((num_requests,), dtype=torch.int32, pin_memory=pinned),
        block_table_host=torch.zeros(
            (num_requests, max_blocks), dtype=torch.int32, pin_memory=pinned
        ),
        num_splits=max(1, min(num_splits, _MAX_SPLITS)),
    )
    return AttentionMetadata(
        mode=ForwardMode.DECODE,
        block_size=block_size,
        rows_per_request=torch.ones(num_requests, dtype=torch.int32, device=target),
        request_of_row=torch.arange(num_requests, dtype=torch.int32, device=target),
        positions=torch.zeros(num_requests, dtype=torch.int32, device=target),
        slot_mapping=torch.zeros(num_requests, dtype=torch.int64, device=target),
        kv_lengths=torch.zeros(num_requests, dtype=torch.int32, device=target),
        block_table=torch.zeros((num_requests, max_blocks), dtype=torch.int32, device=target),
        plan=staging,
    )


def update_graph_metadata(
    meta: AttentionMetadata, kv_lengths: torch.Tensor, block_rows: torch.Tensor
) -> None:
    """Copy ``kv_lengths`` & ``block_rows`` H2D and derive positions/slots directly on GPU."""
    op = "cuda.attention.update_graph_metadata"
    staging = meta.plan
    if not isinstance(staging, CudaDecodeGraphPlan) or not isinstance(
        meta.block_table, torch.Tensor
    ):
        raise BackendError(f"{op}: meta was not created by cuda.attention.graph_metadata")
    staging.kv_lengths_host.copy_(kv_lengths)
    staging.block_table_host.copy_(block_rows)
    meta.kv_lengths.copy_(staging.kv_lengths_host, non_blocking=True)
    meta.block_table.copy_(staging.block_table_host, non_blocking=True)
    build_decode_metadata_gpu(
        meta.kv_lengths,
        meta.block_table,
        meta.positions,
        meta.slot_mapping,
        block_size=meta.block_size,
    )


def _ragged_graph_metadata(
    mode: ForwardMode,
    num_rows: int,
    max_requests: int,
    max_blocks: int,
    block_size: int,
    device: torch.device,
) -> AttentionMetadata:
    if num_rows < 1 or max_requests < 1 or max_blocks < 1 or block_size < 1:
        raise BackendError("cuda.attention ragged graph metadata: dimensions must be positive")
    target = torch.device(device)
    pinned = target.type == "cuda"

    def host(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, pin_memory=pinned)

    staging = CudaRaggedGraphPlan(
        rows_per_request=host((max_requests,), torch.int32),
        request_of_row=host((num_rows,), torch.int32),
        positions=host((num_rows,), torch.int32),
        slot_mapping=host((num_rows,), torch.int64),
        kv_lengths=host((max_requests,), torch.int32),
        block_table=host((max_requests, max_blocks), torch.int32),
    )
    return AttentionMetadata(
        mode=mode,
        block_size=block_size,
        rows_per_request=torch.zeros(max_requests, dtype=torch.int32, device=target),
        request_of_row=torch.zeros(num_rows, dtype=torch.int32, device=target),
        positions=torch.zeros(num_rows, dtype=torch.int32, device=target),
        slot_mapping=torch.zeros(num_rows, dtype=torch.int64, device=target),
        kv_lengths=torch.zeros(max_requests, dtype=torch.int32, device=target),
        block_table=torch.zeros((max_requests, max_blocks), dtype=torch.int32, device=target),
        plan=staging,
    )


def _update_ragged_graph_metadata(
    op: str,
    meta: AttentionMetadata,
    rows_per_request: torch.Tensor,
    kv_lengths: torch.Tensor,
    block_rows: torch.Tensor,
) -> None:
    staging = meta.plan
    if not isinstance(staging, CudaRaggedGraphPlan) or not isinstance(
        meta.block_table, torch.Tensor
    ):
        raise BackendError(f"{op}: meta was not created by cuda ragged graph metadata")
    max_requests = staging.block_table.shape[0]
    num_rows = staging.positions.shape[0]
    block_size = meta.block_size
    rows64 = rows_per_request.long()
    lengths64 = kv_lengths.long()
    req_of_row = torch.repeat_interleave(torch.arange(max_requests, dtype=torch.int64), rows64)
    first_row = torch.cumsum(rows64, dim=0) - rows64
    within = torch.arange(num_rows, dtype=torch.int64) - first_row[req_of_row]
    row_len = lengths64[req_of_row]
    is_padding = row_len == 0
    positions = torch.where(is_padding, 0, row_len - rows64[req_of_row] + within)
    block = block_rows.long()[req_of_row, positions // block_size]
    slots = torch.where(is_padding, 0, block * block_size + positions % block_size)

    staging.rows_per_request.copy_(rows_per_request)
    staging.request_of_row.copy_(req_of_row.to(torch.int32))
    staging.positions.copy_(positions.to(torch.int32))
    staging.slot_mapping.copy_(slots)
    staging.kv_lengths.copy_(kv_lengths)
    staging.block_table.copy_(block_rows)
    for dev_t, host_t in (
        (meta.rows_per_request, staging.rows_per_request),
        (meta.request_of_row, staging.request_of_row),
        (meta.positions, staging.positions),
        (meta.slot_mapping, staging.slot_mapping),
        (meta.kv_lengths, staging.kv_lengths),
        (meta.block_table, staging.block_table),
    ):
        dev_t.copy_(host_t, non_blocking=True)


def verify_graph_metadata(
    num_rows: int, max_requests: int, max_blocks: int, block_size: int, device: torch.device
) -> AttentionMetadata:
    return _ragged_graph_metadata(
        ForwardMode.VERIFY, num_rows, max_requests, max_blocks, block_size, device
    )


def update_verify_graph_metadata(
    meta: AttentionMetadata,
    rows_per_request: torch.Tensor,
    kv_lengths: torch.Tensor,
    block_rows: torch.Tensor,
) -> None:
    _update_ragged_graph_metadata(
        "cuda.attention.update_verify_graph_metadata",
        meta,
        rows_per_request,
        kv_lengths,
        block_rows,
    )


def mixed_graph_metadata(
    num_rows: int, max_requests: int, max_blocks: int, block_size: int, device: torch.device
) -> AttentionMetadata:
    """Allocate fixed metadata buffers for a captured ``MIXED`` (chunked prefill + decode) step."""
    return _ragged_graph_metadata(
        ForwardMode.MIXED, num_rows, max_requests, max_blocks, block_size, device
    )


def update_mixed_graph_metadata(
    meta: AttentionMetadata,
    rows_per_request: torch.Tensor,
    kv_lengths: torch.Tensor,
    block_rows: torch.Tensor,
) -> None:
    """Update fixed ``MIXED`` graph metadata buffers asynchronously."""
    _update_ragged_graph_metadata(
        "cuda.attention.update_mixed_graph_metadata", meta, rows_per_request, kv_lengths, block_rows
    )
