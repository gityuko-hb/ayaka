"""Dual Chunk Attention (DCA) position transforms, domain partitioning, and exact reference.

Implements the training-free Dual Chunk Attention relative position mapping (An et al., 2024;
Qwen2.5-1M) so sequences up to ``max_position_embeddings`` (e.g. 1,010,000) keep every
query-key relative distance strictly inside ``[0, chunk_size - 1]`` while rotating stored
keys only ONCE at write time:

- Let ``C = chunk_size``, ``W = local_size``, ``L = chunk_len = C - W``.
- Every key at absolute position ``j`` is rotated once with ``P_K(j) = j % L in [0, L - 1]``.
- A query at absolute position ``i`` (chunk ``b = i // L``, offset ``r = i % L``) attends
  over up to three disjoint causal key domains merged in one FP32 online softmax:
  1. **Intra-chunk** (``j in [b * L, i]``): ``P_Q_intra(i) = r`` (exact distance ``i - j``).
  2. **Successive-chunk** (only when ``b >= 1`` and ``r < W``, ``j in [(b - 1) * L, b * L)``):
     ``P_Q_succ(i) = r + L in [L, C - 1]`` (exact distance ``i - j`` across the chunk boundary!).
  3. **Inter-chunk** (all earlier chunks ``j < (b - 1) * L`` when ``r < W``, or all earlier
     chunks ``j < b * L`` when ``r >= W``): ``P_Q_inter(i) = C - 1`` (distance in ``[W, C - 1]``).

For every ``0 <= j <= i < C`` (including across ``L = C - W`` up to ``C - 1``), ``P_Q - P_K``
equals the exact standard RoPE distance ``i - j`` with zero discontinuity.

Importing this module does not import torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ayaka.utils.torch_utils import require_torch
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from torch import Tensor

    from ayaka.configs.model import DualChunkAttentionConfig

__all__ = [
    "DcaDomainKind",
    "DcaDomainSlice",
    "dca_attention_reference",
    "dca_chunk_len",
    "dca_domain_slices",
    "dca_group_chunk_id",
    "dca_key_positions",
    "dca_query_positions",
]

type DcaDomainKind = Literal["inter", "succ", "intra"]


@dataclass(frozen=True, slots=True)
class DcaDomainSlice:
    """Half-open absolute key interval ``[start, stop)`` paired with its DCA query domain."""

    kind: DcaDomainKind
    start: int
    stop: int
    q_pos: int

    @property
    def length(self) -> int:
        return self.stop - self.start


def dca_chunk_len(config: DualChunkAttentionConfig) -> int:
    """Return ``chunk_size - local_size``, the period of DCA key positions."""
    return config.chunk_len


def dca_key_positions(positions: Tensor, config: DualChunkAttentionConfig) -> Tensor:
    """Map absolute token positions ``[N]`` to stored DCA key positions ``pos % chunk_len``."""
    torch = require_torch(capability="dca")
    return torch.remainder(positions, config.chunk_len)


def dca_query_positions(
    positions: Tensor, config: DualChunkAttentionConfig
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(q_intra_pos, q_succ_pos, q_inter_pos)`` in ``[0, chunk_size - 1]``.

    - ``q_intra_pos = pos % chunk_len``
    - ``q_succ_pos  = (pos % chunk_len) + chunk_len`` where ``(pos % chunk_len) < local_size``,
      clamped to ``chunk_size - 1`` otherwise
    - ``q_inter_pos = chunk_size - 1``
    """
    torch = require_torch(capability="dca")
    chunk_len = config.chunk_len
    local_size = config.local_size
    c_max = config.chunk_size - 1
    intra = torch.remainder(positions, chunk_len)
    succ = torch.where(
        intra < local_size,
        intra + chunk_len,
        torch.full_like(intra, c_max),
    )
    inter = torch.full_like(intra, c_max)
    return intra, succ, inter


def dca_domain_slices(
    q_pos: int, kv_len: int, config: DualChunkAttentionConfig
) -> tuple[DcaDomainSlice, ...]:
    """Partition valid causal keys ``[0, min(kv_len, q_pos + 1))`` into disjoint DCA domains.

    Returns up to 3 non-empty :class:`DcaDomainSlice` objects in ascending key-position order.
    """
    require_int(q_pos, "q_pos", minimum=0)
    require_int(kv_len, "kv_len", minimum=0)
    causal_end = min(kv_len, q_pos + 1)
    if causal_end <= 0:
        return ()

    chunk_len = config.chunk_len
    local_size = config.local_size
    c_max = config.chunk_size - 1
    chunk_idx = q_pos // chunk_len
    offset = q_pos % chunk_len

    slices: list[DcaDomainSlice] = []
    if chunk_idx == 0:
        slices.append(DcaDomainSlice("intra", 0, causal_end, offset))
        return tuple(slices)

    intra_start = chunk_idx * chunk_len
    if offset < local_size:
        succ_start = (chunk_idx - 1) * chunk_len
        if succ_start > 0:
            inter_stop = min(succ_start, causal_end)
            if inter_stop > 0:
                slices.append(DcaDomainSlice("inter", 0, inter_stop, c_max))
        succ_stop = min(intra_start, causal_end)
        if succ_stop > succ_start:
            slices.append(DcaDomainSlice("succ", succ_start, succ_stop, offset + chunk_len))
    else:
        inter_stop = min(intra_start, causal_end)
        if inter_stop > 0:
            slices.append(DcaDomainSlice("inter", 0, inter_stop, c_max))

    if causal_end > intra_start:
        slices.append(DcaDomainSlice("intra", intra_start, causal_end, offset))
    return tuple(slices)


def dca_group_chunk_id(token_start: int, token_end: int, config: DualChunkAttentionConfig) -> int:
    """Return the DCA chunk owning ``[token_start, token_end)``; reject cross-boundary spans."""
    require_int(token_start, "token_start", minimum=0)
    require_int(token_end, "token_end", minimum=1)
    if token_end <= token_start:
        raise ValueError(f"empty token span [{token_start}, {token_end})")
    chunk_len = config.chunk_len
    start_chunk = token_start // chunk_len
    end_chunk = (token_end - 1) // chunk_len
    if start_chunk != end_chunk:
        raise ValueError(
            f"group [{token_start}, {token_end}) crosses DCA chunk boundary "
            f"{(start_chunk + 1) * chunk_len} (chunk_len={chunk_len})"
        )
    return start_chunk


def dca_attention_reference(
    q_intra: Tensor,
    q_succ: Tensor,
    q_inter: Tensor,
    k_seq: Tensor,
    v_seq: Tensor,
    q_positions: Tensor,
    config: DualChunkAttentionConfig,
    *,
    scale: float,
    sinks: Tensor | None = None,
) -> Tensor:
    """Exact single-request FP32 Dual Chunk Attention reference over pre-rotated DCA keys.

    Args:
        q_intra, q_succ, q_inter: ``[T_q, H_q, D]`` queries rotated by ``dca_query_positions``.
        k_seq, v_seq: ``[T_kv, H_kv, D]`` keys (rotated by ``dca_key_positions``) and values.
        q_positions: ``[T_q]`` integer absolute positions of each query row.
        config: Active :class:`DualChunkAttentionConfig`.
        scale: Attention logit scale (``head_dim ** -0.5``).
        sinks: Optional ``[H_q]`` per-head attention sink logits.

    Returns:
        ``[T_q, H_q, D]`` attention output in ``q_intra.dtype``.
    """
    torch = require_torch(capability="dca")
    t_q, num_heads, head_dim = q_intra.shape
    t_kv, num_kv_heads, _ = k_seq.shape
    group_size = num_heads // num_kv_heads

    k_exp = k_seq.float().repeat_interleave(group_size, dim=1)  # [T_kv, H_q, D]
    v_exp = v_seq.float().repeat_interleave(group_size, dim=1)  # [T_kv, H_q, D]
    out = torch.zeros((t_q, num_heads, head_dim), dtype=torch.float32, device=q_intra.device)

    q_by_kind = {
        "intra": q_intra.float() * scale,
        "succ": q_succ.float() * scale,
        "inter": q_inter.float() * scale,
    }
    pos_cpu = q_positions.detach().cpu()
    pos_list = [int(pos_cpu[i].item()) for i in range(int(pos_cpu.numel()))]

    for row, q_pos in enumerate(pos_list):
        domains = dca_domain_slices(q_pos, t_kv, config)
        if not domains:
            continue
        m_acc = torch.full((num_heads,), float("-inf"), dtype=torch.float32, device=q_intra.device)
        l_acc = torch.zeros((num_heads,), dtype=torch.float32, device=q_intra.device)
        u_acc = torch.zeros((num_heads, head_dim), dtype=torch.float32, device=q_intra.device)

        for dom in domains:
            q_r = q_by_kind[dom.kind][row]  # [H_q, D]
            k_d = k_exp[dom.start : dom.stop]  # [L_d, H_q, D]
            v_d = v_exp[dom.start : dom.stop]  # [L_d, H_q, D]
            scores = torch.einsum("hd,thd->ht", q_r, k_d)  # [H_q, L_d]
            m_d = scores.amax(dim=-1)
            w_d = (scores - m_d.unsqueeze(-1)).exp()
            l_d = w_d.sum(dim=-1)
            u_d = torch.einsum("ht,thd->hd", w_d, v_d)

            m_new = torch.maximum(m_acc, m_d)
            alpha = torch.where(l_acc > 0, (m_acc - m_new).exp(), torch.zeros_like(m_acc))
            beta = (m_d - m_new).exp()
            l_acc = alpha * l_acc + beta * l_d
            u_acc = alpha.unsqueeze(-1) * u_acc + beta.unsqueeze(-1) * u_d
            m_acc = m_new

        if sinks is not None:
            s_f = sinks.float().to(q_intra.device)
            m_new = torch.maximum(m_acc, s_f)
            alpha = torch.where(l_acc > 0, (m_acc - m_new).exp(), torch.zeros_like(m_acc))
            beta = (s_f - m_new).exp()
            l_acc = alpha * l_acc + beta
            u_acc = alpha.unsqueeze(-1) * u_acc
            m_acc = m_new

        out[row] = u_acc / l_acc.clamp_min(1e-30).unsqueeze(-1)

    return out.to(q_intra.dtype)
