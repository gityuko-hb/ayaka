"""Native CUDA implementation of :class:`ayaka.ops.relative_attention.RelativeAttentionOps`.

Decode and verify steps run through fused CUDA kernels (``ayaka_rel_attn_window_decode`` and
``ayaka_rel_attn_paged_decode``) with zero host synchronization and full CUDA-Graph safety.
A prefill over the sliding window has a kernel too (``ayaka_rel_attn_window_prefill``), launched
once per request. Prefill over the paged cache and unsupported head widths (> 256) delegate to the
exact PyTorch reference.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import torch

from ayaka.core.errors import BackendError
from ayaka.core.types import ForwardMode
from ayaka.ops.backends.cuda import kernels
from ayaka.ops.backends.torch import relative_attention as torch_rel
from ayaka.ops.backends.torch._checks import require_compute_dtype, require_like
from ayaka.ops.backends.torch.kvcache import require_buffers
from ayaka.ops.kvcache import FP8_E4M3_CODEC

if TYPE_CHECKING:
    from ayaka.ops.attention import AttentionMetadata
    from ayaka.ops.kvcache import KVBuffers
    from ayaka.ops.relative_attention import WindowSpan

__all__ = ["advance_window", "attend_paged", "attend_window"]

_MAX_CUDA_HEAD_DIM: Final = 256


def attend_paged(
    q: torch.Tensor,
    rel_states: torch.Tensor,
    rel_profile: torch.Tensor,
    sinks: torch.Tensor,
    buffers: KVBuffers,
    meta: AttentionMetadata,
    out: torch.Tensor,
    *,
    scale: float,
) -> None:
    if (
        meta.mode not in (ForwardMode.DECODE, ForwardMode.VERIFY)
        or not q.is_cuda
        or buffers.head_dim > _MAX_CUDA_HEAD_DIM
        or not kernels.has_relative_attention()
    ):
        torch_rel.attend_paged(q, rel_states, rel_profile, sinks, buffers, meta, out, scale=scale)
        return

    op = "relative_attention.attend_paged"
    require_buffers(op, buffers)
    kv_heads, head_dim, block_size = buffers.num_kv_heads, buffers.head_dim, buffers.block_size
    _check(op, q, rel_states, rel_profile, sinks, out, kv_heads, head_dim)
    if not isinstance(meta.block_table, torch.Tensor):
        raise BackendError(f"{op}: the step has no block table tensor", context={"op": op})
    if meta.block_size != block_size:
        raise BackendError(
            f"{op}: the step was planned for blocks of {meta.block_size} positions but the cache "
            f"has blocks of {block_size}",
            context={"op": op, "argument": "meta"},
        )
    table, lengths = meta.block_table, meta.kv_lengths
    if meta.mode is ForwardMode.VERIFY:
        table, lengths = torch_rel.paged_rows(meta, table)
    bias = torch.matmul(rel_states.float(), rel_profile.float())
    kernels.rel_attn_paged_decode(
        q,
        bias,
        sinks,
        buffers.k,
        buffers.v,
        table,
        lengths,
        out,
        num_kv_heads=kv_heads,
        block_size=block_size,
        layout=buffers.layout,
        is_fp8_cache=buffers.codec == FP8_E4M3_CODEC,
        scale=scale,
        k_scale=buffers.k_scale,
        v_scale=buffers.v_scale,
    )


def attend_window(
    q: torch.Tensor,
    kv: torch.Tensor,
    rel_states: torch.Tensor,
    rel_profile: torch.Tensor,
    sinks: torch.Tensor,
    ring: torch.Tensor,
    out: torch.Tensor,
    *,
    scale: float,
    slots: torch.Tensor,
    positions: torch.Tensor,
    spans: tuple[WindowSpan, ...] | None,
) -> None:
    if (
        (spans is not None and not kernels.has_relative_window_prefill())
        or not q.is_cuda
        or not ring.is_contiguous()
        or ring.ndim != 4
        or ring.shape[3] > _MAX_CUDA_HEAD_DIM
        or not kernels.has_relative_attention()
    ):
        torch_rel.attend_window(
            q,
            kv,
            rel_states,
            rel_profile,
            sinks,
            ring,
            out,
            scale=scale,
            slots=slots,
            positions=positions,
            spans=spans,
        )
        return

    op = "relative_attention.attend_window"
    require_compute_dtype(op, "ring", ring)
    if ring.shape[1] % 2:
        raise BackendError(
            f"{op}: ring must be [slots, 2 * kv_heads, entries, head_dim], got {list(ring.shape)}",
            context={"op": op, "argument": "ring"},
        )
    _, both, entries, head_dim = ring.shape
    kv_heads = both // 2
    _check(op, q, rel_states, rel_profile, sinks, out, kv_heads, head_dim)
    require_like(op, "kv", kv, (q.shape[0], both, head_dim), ring.dtype)
    if rel_profile.shape[1] > entries:
        raise BackendError(
            f"{op}: rel_profile covers {rel_profile.shape[1]} distances, the ring {entries}",
            context={"op": op, "argument": "rel_profile"},
        )
    if spans is None and slots.shape[0] != q.shape[0]:
        raise BackendError(
            f"{op}: a step without spans needs a slot per row, got {q.shape[0]} rows for "
            f"{slots.shape[0]} slots",
            context={"op": op, "argument": "slots"},
        )
    bias = torch.matmul(rel_states.float(), rel_profile.float())
    if spans is None:
        kernels.rel_attn_window_decode(q, kv, bias, sinks, ring, slots, positions, out, scale=scale)
        return
    sinks, target = sinks.float(), out if out.is_contiguous() else torch.empty_like(q)
    for slot, first, count, start in spans:
        if not count:
            continue
        rows = slice(first, first + count)
        kernels.rel_attn_window_prefill(
            q[rows],
            kv[rows],
            bias[rows],
            sinks[rows],
            ring,
            target[rows],
            slot=slot,
            start=start,
            scale=scale,
        )
    if target is not out:
        out.copy_(target)


def advance_window(ring: torch.Tensor, kv: torch.Tensor, start: int) -> None:
    torch_rel.advance_window(ring, kv, start)


def _check(
    op: str,
    q: torch.Tensor,
    rel_states: torch.Tensor,
    rel_profile: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    kv_heads: int,
    head_dim: int,
) -> None:
    require_compute_dtype(op, "q", q)
    heads = q.shape[1] if q.ndim == 3 else 0
    if heads == 0 or heads % kv_heads or q.shape[2] != head_dim:
        raise BackendError(
            f"{op}: q must be [rows, a multiple of {kv_heads} heads, {head_dim}], "
            f"got {list(q.shape)}",
            context={"op": op, "argument": "q"},
        )
    require_like(op, "out", out, q.shape, q.dtype)
    require_like(op, "sinks", sinks, (q.shape[0], heads), sinks.dtype)
    if rel_profile.ndim != 2:
        raise BackendError(
            f"{op}: rel_profile must be [d_rel, extent], got {list(rel_profile.shape)}",
            context={"op": op, "argument": "rel_profile"},
        )
    require_like(
        op,
        "rel_states",
        rel_states,
        (q.shape[0], heads, rel_profile.shape[0]),
        rel_states.dtype,
    )
