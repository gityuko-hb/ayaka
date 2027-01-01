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
from ayaka.ops.backends.cuda._prefill import (
    decodes_at_the_end,
    fits_sdpa,
    prefill_sdpa,
    sdpa_beats_tiles,
)
from ayaka.ops.backends.cuda._shared_prefix import MIN_REQUESTS, shared_places
from ayaka.ops.backends.cuda.kernels import (
    build_decode_metadata_gpu,
    has_decode_segments,
    has_ragged_tiles,
    has_shared_decode,
    paged_decode_segments,
    paged_decode_shared,
    paged_decode_splitkv,
    paged_ragged_attention,
)
from ayaka.ops.backends.torch._checks import (
    require_compute_dtype,
    require_index_tensor,
    require_like,
)
from ayaka.ops.backends.torch.kvcache import nhd_view, require_buffers
from ayaka.ops.kvcache import FP8_E4M3_CODEC, RAW_CODEC

if TYPE_CHECKING:
    from ayaka.ops.kvcache import KVBuffers

__all__ = [
    "CudaAttentionPlan",
    "CudaDecodeGraphPlan",
    "CudaRaggedGraphPlan",
    "SharedTokens",
    "attend",
    "choose_num_splits",
    "decode_bucket_compatible",
    "graph_metadata",
    "mixed_graph_metadata",
    "plan",
    "shares_prefixes",
    "update_graph_metadata",
    "update_mixed_graph_metadata",
    "update_verify_graph_metadata",
    "verify_graph_metadata",
]

_SUPPORTED_HEAD_DIMS: Final[frozenset[int]] = frozenset({64, 128, 192, 256})
_MAX_SPLITS: Final[int] = 8


@dataclass(frozen=True, slots=True, eq=False)
class SharedTokens:
    """Which decoding requests read their common tokens together, on the device.

    Attributes:
        places: ``[3, requests]``, the ``groups`` of ``ayaka_paged_decode_shared``.
        alone: Cached tokens of the other requests, and 0 for those in a group.
        host: Both of them after each other, ``[4, requests]`` in pinned memory.
    """

    places: torch.Tensor
    alone: torch.Tensor
    host: torch.Tensor

    @classmethod
    def allocate(cls, requests: int, device: torch.device) -> SharedTokens:
        """For a step of ``requests``, none of them in a group yet."""
        both = torch.zeros((4, requests), dtype=torch.int32, device=device)
        pinned = device.type == "cuda"
        return cls(both[:3], both[3], torch.zeros_like(both, device="cpu", pin_memory=pinned))

    def update(self, kv_lengths: torch.Tensor, block_rows: torch.Tensor, block_size: int) -> bool:
        """Find the groups of a step from its host tensors. Returns whether there are any."""
        lengths = kv_lengths.numpy()
        found = shared_places(block_rows.numpy(), lengths, block_size)
        host = self.host.numpy()
        host[3] = lengths
        if found is None:
            host[0] = -1
            host[1:3] = 0
        else:
            host[:3] = found
            host[3, found[0][found[0] >= 0]] = 0
        self.places.copy_(self.host[:3], non_blocking=True)
        self.alone.copy_(self.host[3], non_blocking=True)
        return found is not None


@dataclass(frozen=True, slots=True)
class CudaAttentionPlan:
    """Lightweight marker for eager CUDA attention steps.

    ``shared`` is about the requests of a decode step, or those at the end of a mixed one.
    """

    num_splits: int
    host_rows: tuple[int, ...] | None = None
    host_lengths: tuple[int, ...] | None = None
    shared: SharedTokens | None = None


@dataclass(frozen=True, slots=True, eq=False)
class CudaDecodeGraphPlan:
    """Host staging + fixed Split-KV workspace for CUDA-Graph decode buckets."""

    kv_lengths_host: torch.Tensor
    block_table_host: torch.Tensor
    num_splits: int
    shared: SharedTokens | None = None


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
    tuple[int, int, int, int, int],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None],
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
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if num_splits <= 1:
        return None, None, None, None
    key = (int(device.index or 0), batch, num_heads, head_dim, num_splits)
    cached = _splitkv_cache.get(key)
    if cached is None:
        po = torch.empty(
            (batch, num_heads, num_splits, head_dim), dtype=torch.float32, device=device
        )
        pm = torch.empty((batch, num_heads, num_splits), dtype=torch.float32, device=device)
        pl = torch.empty((batch, num_heads, num_splits), dtype=torch.float32, device=device)
        capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        cnt = (
            None
            if capturing
            else torch.zeros((batch * num_heads,), dtype=torch.int32, device=device)
        )
        cached = (po, pm, pl, cnt)
        if not capturing:
            _splitkv_cache[key] = cached
    return cached


def _default_decode_splits(batch: int) -> int:
    """Deterministic Split-KV count shared by eager and CUDA-graph decode.

    Only for what :func:`paged_decode_segments` does not take. It rounds the same way in a batch of
    any size, so next to it the other kernel has to as well.
    """
    if batch <= 8 or has_decode_segments():
        return 4
    return 1


def shares_prefixes() -> bool:
    """Whether ``plan`` and ``graph_metadata`` can be asked to ``share_prefixes``."""
    return has_shared_decode() and has_decode_segments()


def _shared_tokens(
    kv_lengths: torch.Tensor, block_rows: torch.Tensor, block_size: int, device: torch.device
) -> SharedTokens | None:
    """The groups among decoding requests, from the host tensors of an eager step."""
    requests = int(kv_lengths.shape[0])
    if requests < MIN_REQUESTS:
        return None
    shared = SharedTokens.allocate(requests, device)
    return shared if shared.update(kv_lengths, block_rows, block_size) else None


def plan(
    mode: ForwardMode,
    rows_per_request: torch.Tensor,
    kv_lengths: torch.Tensor,
    block_rows: torch.Tensor,
    block_size: int,
    *,
    host_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    share_prefixes: bool = False,
) -> AttentionMetadata:
    """Build step attention metadata on GPU without Python row loops.

    With ``share_prefixes`` and ``host_inputs``, decoding requests whose tables begin with the same
    blocks read them together. That is faster for many of them, and rounds differently.
    """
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
            plan=CudaAttentionPlan(
                num_splits=_default_decode_splits(batch),
                shared=_shared_tokens(*host_inputs[1:], block_size, device)
                if share_prefixes and host_inputs is not None
                else None,
            ),
        )

    host_rows: tuple[int, ...] | None = None
    host_lengths: tuple[int, ...] | None = None
    shared: SharedTokens | None = None
    if host_inputs is not None:
        h_rows, h_lens, h_table = host_inputs
        host_rows = tuple(int(h_rows[i].item()) for i in range(int(h_rows.numel())))
        host_lengths = tuple(int(h_lens[i].item()) for i in range(int(h_lens.numel())))
        total_rows = sum(host_rows)
        if share_prefixes and mode is ForwardMode.MIXED:
            decodes = decodes_at_the_end(host_rows)
            first = batch - decodes
            shared = _shared_tokens(h_lens[first:], h_table[first:], block_size, device)
    else:
        total_rows = int(rows64.sum().item())
    if mode is ForwardMode.IDLE and total_rows > 0:
        raise BackendError(f"{op}: IDLE step cannot have {total_rows} rows", context={"op": op})

    req_of_row = torch.repeat_interleave(
        torch.arange(batch, device=device), rows64, output_size=total_rows
    )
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
        plan=CudaAttentionPlan(
            num_splits=1,
            host_rows=host_rows,
            host_lengths=host_lengths,
            shared=shared,
        ),
    )


plan_with_mirrors = plan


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

    if meta.mode is ForwardMode.DECODE and _uses_decode_splitkv(q_c.dtype):
        batch = int(q_c.shape[0])
        if isinstance(meta.plan, CudaDecodeGraphPlan) or (
            isinstance(meta.plan, CudaAttentionPlan) and meta.plan.num_splits > 0
        ):
            splits = meta.plan.num_splits
        else:
            splits = choose_num_splits(batch, heads, device=q_c.device)
        _attend_decode(
            q_c,
            buffers,
            bt,
            kv_lens,
            out,
            scale=scale,
            window=window,
            sinks=sinks_f32,
            num_splits=splits,
            shared=meta.plan.shared
            if isinstance(meta.plan, CudaAttentionPlan | CudaDecodeGraphPlan)
            else None,
        )
        return

    if (
        meta.mode is ForwardMode.PREFILL
        and not is_fp8
        and sinks is None
        and window is None
        and q_c.dtype in (torch.float16, torch.bfloat16)
        and isinstance(meta.plan, CudaAttentionPlan)
        and meta.plan.host_rows is not None
        and meta.plan.host_lengths is not None
        and fits_sdpa(
            meta.plan.host_rows,
            meta.plan.host_lengths,
            q_c.shape[1],
            buffers.num_kv_heads,
            q_c.shape[2],
            buffers.block_size,
        )
        and (
            not has_ragged_tiles(buffers.block_size)
            or sdpa_beats_tiles(meta.plan.host_rows, meta.plan.host_lengths, q_c.shape[2])
        )
    ):
        prefill_sdpa(
            q_c,
            nhd_view(buffers.k, buffers),
            nhd_view(buffers.v, buffers),
            bt,
            meta.plan.host_rows,
            meta.plan.host_lengths,
            out,
            scale=scale,
        )
        return

    decodes = 0
    if (
        meta.mode is ForwardMode.MIXED
        and _uses_decode_splitkv(q_c.dtype)
        and isinstance(meta.plan, CudaAttentionPlan)
    ):
        decodes = decodes_at_the_end(meta.plan.host_rows)
    rows = int(q_c.shape[0]) - decodes
    if decodes:
        _attend_decode(
            q_c[rows:],
            buffers,
            bt[-decodes:],
            kv_lens[-decodes:],
            out[rows:],
            scale=scale,
            window=window,
            sinks=sinks_f32,
            num_splits=_default_decode_splits(decodes),
            shared=cast("CudaAttentionPlan", meta.plan).shared,
        )
    paged_ragged_attention(
        q_c[:rows],
        buffers.k,
        buffers.v,
        bt,
        kv_lens,
        meta.request_of_row[:rows],
        meta.positions[:rows],
        out[:rows],
        block_size=buffers.block_size,
        layout=buffers.layout,
        is_fp8=is_fp8,
        scale=scale,
        k_scale=buffers.k_scale,
        v_scale=buffers.v_scale,
        window=window,
        sinks=sinks_f32,
    )


def _uses_decode_splitkv(dtype: torch.dtype) -> bool:
    """Whether single-row decode steps may dispatch to Split-KV.

    In FP32 a different reduction order can reverse nearly tied logits, so DECODE, VERIFY, and the
    single-row tail of MIXED share the same per-query ragged reduction.
    """
    return dtype != torch.float32


def _attend_decode(
    q: torch.Tensor,
    buffers: KVBuffers,
    block_table: torch.Tensor,
    kv_lengths: torch.Tensor,
    out: torch.Tensor,
    *,
    scale: float,
    window: int | None,
    sinks: torch.Tensor | None,
    num_splits: int,
    shared: SharedTokens | None = None,
) -> None:
    """One row per request, which sees everything its request has cached."""

    def segments(lengths: torch.Tensor) -> bool:
        return paged_decode_segments(
            q,
            buffers.k,
            buffers.v,
            block_table,
            lengths,
            out,
            block_size=buffers.block_size,
            layout=buffers.layout,
            is_fp8=buffers.codec == FP8_E4M3_CODEC,
            scale=scale,
            k_scale=buffers.k_scale,
            v_scale=buffers.v_scale,
            window=window,
            sinks=sinks,
        )

    # The first launch writes zeros for the requests it is told have no tokens; the second one
    # replaces them. A window would hide some of the common tokens from some of the requests.
    if (
        shared is not None
        and window is None
        and segments(shared.alone)
        and paged_decode_shared(
            q,
            buffers.k,
            buffers.v,
            block_table,
            kv_lengths,
            shared.places,
            out,
            block_size=buffers.block_size,
            layout=buffers.layout,
            is_fp8=buffers.codec == FP8_E4M3_CODEC,
            scale=scale,
            k_scale=buffers.k_scale,
            v_scale=buffers.v_scale,
            sinks=sinks,
        )
    ):
        return
    if segments(kv_lengths):
        return
    batch, heads = int(q.shape[0]), int(q.shape[1])
    po, pm, pl, cnt = _splitkv_workspace(q.device, batch, heads, buffers.head_dim, num_splits)
    paged_decode_splitkv(
        q,
        buffers.k,
        buffers.v,
        block_table,
        kv_lengths,
        out,
        block_size=buffers.block_size,
        layout=buffers.layout,
        is_fp8=buffers.codec == FP8_E4M3_CODEC,
        scale=scale,
        k_scale=buffers.k_scale,
        v_scale=buffers.v_scale,
        window=window,
        sinks=sinks,
        num_splits=num_splits,
        partial_o=po,
        partial_m=pm,
        partial_l=pl,
        counters=cnt,
    )


def decode_bucket_compatible(batch: int, bucket: int) -> bool:
    """Avoid changing the reduction order when padding a decode batch."""
    return _default_decode_splits(batch) == _default_decode_splits(bucket)


def graph_metadata(
    num_requests: int,
    max_blocks: int,
    block_size: int,
    device: torch.device,
    *,
    num_splits: int | None = None,
    share_prefixes: bool = False,
) -> AttentionMetadata:
    """Allocate fixed decode graph metadata; slot_mapping & positions are built on GPU.

    With ``share_prefixes``, a graph for enough requests can read the tokens they have in common
    once; which of them do is part of what :func:`update_graph_metadata` writes.
    """
    if num_requests < 1 or max_blocks < 1 or block_size < 1:
        raise BackendError("cuda.attention.graph_metadata: dimensions must be positive")
    target = torch.device(device)
    pinned = target.type == "cuda"
    resolved_splits = _default_decode_splits(num_requests) if num_splits is None else num_splits
    staging = CudaDecodeGraphPlan(
        kv_lengths_host=torch.zeros((num_requests,), dtype=torch.int32, pin_memory=pinned),
        block_table_host=torch.zeros(
            (num_requests, max_blocks), dtype=torch.int32, pin_memory=pinned
        ),
        num_splits=max(1, min(resolved_splits, _MAX_SPLITS)),
        shared=SharedTokens.allocate(num_requests, target)
        if share_prefixes and num_requests >= MIN_REQUESTS
        else None,
    )
    if staging.shared is not None:
        staging.shared.places[0] = -1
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
    if staging.shared is not None:
        staging.shared.update(staging.kv_lengths_host, staging.block_table_host, meta.block_size)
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
    import numpy as np

    staging = meta.plan
    if not isinstance(staging, CudaRaggedGraphPlan) or not isinstance(
        meta.block_table, torch.Tensor
    ):
        raise BackendError(f"{op}: meta was not created by cuda ragged graph metadata")
    num_rows = staging.positions.shape[0]
    block_size = meta.block_size

    rows_np = rows_per_request.numpy()
    lens_np = kv_lengths.numpy()
    bt_np = block_rows.numpy()

    req_np = staging.request_of_row.numpy()
    pos_np = staging.positions.numpy()
    slot_np = staging.slot_mapping.numpy()
    offset = 0
    for req_idx in range(len(rows_np)):
        cnt = int(rows_np[req_idx])
        if cnt <= 0:
            continue
        end = min(offset + cnt, num_rows)
        actual = end - offset
        req_np[offset:end] = req_idx
        kv_l = int(lens_np[req_idx])
        if kv_l <= 0:
            pos_np[offset:end] = 0
            slot_np[offset:end] = 0
        else:
            start_p = kv_l - cnt
            p_slice = np.arange(start_p, start_p + actual, dtype=np.int32)
            pos_np[offset:end] = p_slice
            blk_ids = bt_np[req_idx, p_slice // block_size].astype(np.int64, copy=False)
            slot_np[offset:end] = blk_ids * block_size + (p_slice % block_size)
        offset = end
        if offset >= num_rows:
            break
    if offset < num_rows:
        req_np[offset:] = 0
        pos_np[offset:] = 0
        slot_np[offset:] = 0

    staging.rows_per_request.copy_(rows_per_request)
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
