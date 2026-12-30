"""SealKV Tiered partial-softmax attention contract and exact FP32 online-softmax reduction.

All attention domains in SealKV Tiered — hot GPU BF16 (sink + recent), cold RAM staging slabs,
optional mean-V tail compensation, and fallback escalation reads — produce unnormalized
FP32 :class:`PartialAttentionState` triples ``(u, m, l)`` merged through a single exact
online softmax.

Importing this module does not import torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Protocol

from ayaka.utils.torch_utils import require_torch

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

__all__ = [
    "PartialAttentionState",
    "SealKVTieredOps",
    "empty_partial",
    "finalize_partial",
    "merge_partials_fp32",
    "partial_from_scores",
]


class PartialAttentionState(NamedTuple):
    """Unnormalized FP32 online-softmax accumulator for one attention domain.

    Attributes:
        u: Unnormalized numerator ``sum_t exp(s_t - m) * v_t`` of shape ``[B, H, D]`` (FP32).
        m: Running maximum logit ``max_t s_t`` of shape ``[B, H]`` (FP32; ``-inf`` when empty).
        l: Running denominator ``sum_t exp(s_t - m)`` of shape ``[B, H]`` (FP32; ``0`` when empty).
    """

    u: Tensor
    m: Tensor
    l: Tensor  # noqa: E741


def validate_group_index_inputs(
    block_ids: Tensor,
    slots: Tensor,
    counts: Tensor,
    chunks: Tensor,
    *,
    max_slots: int,
    num_blocks: int,
) -> None:
    """Check logical IDs before narrowing to the native int32/uint16 ABI."""
    torch = require_torch(capability="sealkv_tiered")
    if block_ids.ndim != 2 or block_ids.shape[1] != 8:
        raise ValueError("expected block_ids shape [groups, 8]")
    groups = block_ids.shape[0]
    integers = (torch.int16, torch.int32, torch.int64, torch.uint16, torch.uint8)
    for name, value in (("slots", slots), ("tok_counts", counts), ("dca_chunk_ids", chunks)):
        if value.shape != (groups,):
            raise ValueError(f"{name} length must match num_groups")
        if value.dtype not in integers:
            raise ValueError(f"{name} must contain integer values")
    if block_ids.dtype not in integers:
        raise ValueError("block_ids must contain integer values")
    if groups == 0:
        return
    slot_ids, n, ids, dca = slots.long(), counts.long(), block_ids.long(), chunks.long()
    valid = (
        ((slot_ids > 0) & (slot_ids < max_slots)).all()
        & ((n > 0) & (n <= 128)).all()
        & ((ids > 0) & (ids < num_blocks)).all()
        & ((dca >= 0) & (dca <= 0x7FFF_FFFF)).all()
    )
    message = "invalid group index slot, block_ids, tok_counts or dca_chunk_ids"
    if valid.is_cuda and torch.cuda.is_current_stream_capturing():
        torch._assert_async(valid, message)
    elif not bool(valid.item()):
        raise ValueError(message)


def empty_partial(
    batch: int, num_heads: int, head_dim: int, *, device: object
) -> PartialAttentionState:
    """Create an empty identity :class:`PartialAttentionState` (``l = 0, m = -inf``)."""
    torch = require_torch(capability="sealkv_tiered")
    return PartialAttentionState(
        u=torch.zeros((batch, num_heads, head_dim), dtype=torch.float32, device=device),
        m=torch.full((batch, num_heads), float("-inf"), dtype=torch.float32, device=device),
        l=torch.zeros((batch, num_heads), dtype=torch.float32, device=device),
    )


def partial_from_scores(scores: Tensor, v: Tensor) -> PartialAttentionState:
    """Build a :class:`PartialAttentionState` from logits ``[B, H, T]`` and ``v`` ``[B, H, T, D]``.

    Handles empty ``T == 0`` and rows whose logits are all ``-inf`` without producing NaN.
    """
    torch = require_torch(capability="sealkv_tiered")
    batch, heads, seq = int(scores.shape[0]), int(scores.shape[1]), int(scores.shape[2])
    head_dim = int(v.shape[-1])
    if seq == 0:
        return empty_partial(batch, heads, head_dim, device=scores.device)

    s_f = scores.float()
    v_f = v.float()
    m = s_f.amax(dim=-1)  # [B, H]
    finite = torch.isfinite(m)
    safe_m = torch.where(finite, m, torch.zeros_like(m))
    w = torch.where(
        finite.unsqueeze(-1),
        (s_f - safe_m.unsqueeze(-1)).exp(),
        torch.zeros_like(s_f),
    )
    l_sum = w.sum(dim=-1)
    u = torch.einsum("bht,bhtd->bhd", w, v_f)
    m_out = torch.where(l_sum > 0, safe_m, torch.full_like(m, float("-inf")))
    return PartialAttentionState(u=u, m=m_out, l=l_sum)


def merge_partials_fp32(
    parts: Sequence[PartialAttentionState],
    *,
    sinks: Tensor | None = None,
) -> PartialAttentionState:
    """Exact FP32 FlashAttention online-softmax merge over any number of disjoint domains.

    Empty domains (``l == 0`` or ``m == -inf``) are skipped cleanly with zero NaN propagation.
    Optional ``sinks`` (``[H]`` or per-query ``[B, H]``) adds a virtual sink key to the
    denominator without adding to ``u``.
    """
    torch = require_torch(capability="sealkv_tiered")
    if not parts:
        raise ValueError("merge_partials_fp32 requires at least one PartialAttentionState")
    first = parts[0]
    batch, heads, head_dim = first.u.shape
    device = first.u.device

    m_acc = torch.full((batch, heads), float("-inf"), dtype=torch.float32, device=device)
    l_acc = torch.zeros((batch, heads), dtype=torch.float32, device=device)
    u_acc = torch.zeros((batch, heads, head_dim), dtype=torch.float32, device=device)

    for part in parts:
        active = (part.l > 0.0) & torch.isfinite(part.m)
        if not bool(active.any().item()):
            continue
        safe_part_m = torch.where(active, part.m, torch.full_like(part.m, float("-inf")))
        m_new = torch.maximum(m_acc, safe_part_m)
        safe_m_new = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))

        acc_active = (l_acc > 0.0) & torch.isfinite(m_acc)
        alpha = torch.where(
            acc_active,
            (torch.where(acc_active, m_acc, safe_m_new) - safe_m_new).exp(),
            torch.zeros_like(m_acc),
        )
        beta = torch.where(
            active,
            (torch.where(active, safe_part_m, safe_m_new) - safe_m_new).exp(),
            torch.zeros_like(m_acc),
        )
        l_acc = alpha * l_acc + beta * part.l
        u_acc = alpha.unsqueeze(-1) * u_acc + beta.unsqueeze(-1) * part.u
        m_acc = torch.where(l_acc > 0.0, safe_m_new, torch.full_like(m_acc, float("-inf")))

    if sinks is not None:
        s_raw = sinks.float().to(device)
        s_f = (
            s_raw.unsqueeze(0).expand(batch, heads)
            if s_raw.ndim == 1
            else s_raw.reshape(batch, heads)
        )
        m_new = torch.maximum(m_acc, s_f)
        acc_active = (l_acc > 0.0) & torch.isfinite(m_acc)
        alpha = torch.where(
            acc_active,
            (torch.where(acc_active, m_acc, m_new) - m_new).exp(),
            torch.zeros_like(m_acc),
        )
        beta = (s_f - m_new).exp()
        l_acc = alpha * l_acc + beta
        u_acc = alpha.unsqueeze(-1) * u_acc
        m_acc = m_new

    return PartialAttentionState(u=u_acc, m=m_acc, l=l_acc)


def finalize_partial(state: PartialAttentionState, *, dtype: object) -> Tensor:
    """Normalize ``u / l`` in FP32 and cast to compute ``dtype`` (zeros where ``l == 0``)."""
    torch = require_torch(capability="sealkv_tiered")
    denom = state.l.clamp_min(1e-30).unsqueeze(-1)
    out = torch.where(state.l.unsqueeze(-1) > 0.0, state.u / denom, torch.zeros_like(state.u))
    return out.to(dtype=dtype)


class SealKVTieredOps(Protocol):
    """Backend contract for SealKV Tiered resident index building and tiered slab decode."""

    def slab_decode_partial(
        self,
        q: Tensor,
        slab_k: Tensor,
        slab_v: Tensor,
        group_tok_counts: Tensor,
        signs: Tensor,
        *,
        num_kv_heads: int,
        k_bits: int,
        v_bits: int,
        codec: str,
        scale: float,
    ) -> PartialAttentionState:
        """Compute exact FP32 partial attention over staged cold groups ``[B, Hkv, G, 8*rec]``."""
        ...
