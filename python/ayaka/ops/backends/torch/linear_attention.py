"""Reference linear-attention ops (causal conv1d, Gated DeltaNet, Kimi Delta Attention)."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, NamedTuple, cast

import torch
from torch.nn import functional

from ayaka.core.errors import BackendError
from ayaka.ops.backends.torch._checks import (
    require_compute_dtype,
    require_index_tensor,
    require_like,
)
from ayaka.ops.backends.torch.fp8_gemm import has_triton

if TYPE_CHECKING:
    from ayaka.ops.linear_attention import GDNCommitMode

__all__ = [
    "GatedDeltaFactors",
    "LinearVerifyScratch",
    "causal_conv1d",
    "causal_conv1d_commit",
    "causal_conv1d_verify",
    "gated_delta_commit_factors",
    "gated_delta_rule",
    "gated_delta_verify",
    "gated_delta_verify_factor",
    "kda_recurrence",
    "validate_conv1d_inputs",
    "validate_delta_inputs",
    "verify_graph_safe",
]


def _l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)
    return x * inv_norm


def validate_conv1d_inputs(
    op: str,
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    state_slots: torch.Tensor,
    out: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, int, int, int]:
    """Validate shapes/dtypes for causal conv1d and return ``(weight_2d, rows, conv_dim, K)``."""
    require_compute_dtype(op, "x", x)
    if x.ndim != 2:
        raise BackendError(f"{op}: x must be 2D [N, conv_dim], got {list(x.shape)}")
    rows, conv_dim = x.shape
    require_like(op, "out", out, x.shape, x.dtype)
    if weight.ndim == 3 and weight.shape[1] == 1:
        w2 = weight[:, 0, :]
    elif weight.ndim == 2:
        w2 = weight
    else:
        raise BackendError(
            f"{op}: weight must be [conv_dim, K] or [conv_dim, 1, K], got {list(weight.shape)}"
        )
    if w2.shape[0] != conv_dim:
        raise BackendError(f"{op}: weight conv_dim {w2.shape[0]} != x conv_dim {conv_dim}")
    kernel_size = int(w2.shape[1])
    if (
        conv_state.ndim != 3
        or conv_state.shape[1] != conv_dim
        or conv_state.shape[2] != kernel_size
    ):
        raise BackendError(
            f"{op}: conv_state must be [max_slots, {conv_dim}, {kernel_size}], "
            f"got {list(conv_state.shape)}"
        )
    require_index_tensor(op, "state_slots", state_slots, ndim=1)
    if bias is not None:
        require_like(op, "bias", bias, (conv_dim,), bias.dtype)
    return w2, rows, conv_dim, kernel_size


def _host_ints(tensor: torch.Tensor) -> list[int]:
    return [int(x) for x in cast("list[int]", tensor.tolist())]  # pyright: ignore[reportUnknownMemberType]


def _continue_conv1d(
    seq_x: torch.Tensor, state: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """Depthwise convolution and SiLU of ``seq_x`` ``[C, rows]`` after ``state``: ``[rows, C]``."""
    conv_dim, kernel_size = weight.shape
    if kernel_size > 1:
        prefix = state[:, -(kernel_size - 1) :].float()  # [C, K-1]
        seq_x = torch.cat([prefix, seq_x], dim=-1)  # [C, K-1 + rows]
    convolved = functional.conv1d(
        seq_x.unsqueeze(0), weight.unsqueeze(1), bias=bias, groups=conv_dim
    ).squeeze(0)
    return functional.silu(convolved).transpose(0, 1)


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    state_slots: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    is_prefill: bool,
    out: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> None:
    op = "linear_attention.causal_conv1d"
    w2, rows, conv_dim, kernel_size = validate_conv1d_inputs(
        op, x, weight, conv_state, state_slots, out, bias
    )
    if rows == 0:
        return

    w_fp32 = w2.float()
    b_fp32 = bias.float() if bias is not None else None
    if not is_prefill:
        # Single-row decode: CUDA-graph safe (fixed-shape tensor ops, zero host sync).
        if rows != state_slots.shape[0]:
            raise BackendError(
                f"{op}: decode requires 1 row per slot ({state_slots.shape[0]}), got {rows}"
            )
        if x.is_cuda and kernel_size >= 1 and has_triton():
            from ayaka.ops.backends.triton.linear_attention import launch_causal_conv1d_decode

            launch_causal_conv1d_decode(
                x, w2, bias, conv_state, state_slots, out, conv_dim, kernel_size
            )
            return
        slots = state_slots.long()
        prev = conv_state[slots]  # [B, C, K]
        updated = torch.cat([prev[:, :, 1:], x.to(conv_state.dtype).unsqueeze(-1)], dim=-1)
        conv_state.index_copy_(0, slots, updated)
        acc = (updated.float() * w_fp32[None, :, :]).sum(dim=-1)
        if b_fp32 is not None:
            acc = acc + b_fp32[None, :]
        res = functional.silu(acc).to(out.dtype)
        res = torch.where((slots > 0)[:, None], res, 0.0)
        out.copy_(res)
        return

    # Variable-length ragged prefill: continues seamlessly from prior conv_state (if chunk > 1).
    require_index_tensor(op, "cu_seqlens", cu_seqlens, ndim=1)
    if x.is_cuda and cu_seqlens.shape[0] == state_slots.shape[0] + 1:
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        if cuda_kernels.is_available() and cuda_kernels.gdn_conv_prefill(
            x,
            w2,
            bias,
            conv_state,
            state_slots.to(torch.int32).contiguous(),
            cu_seqlens.to(torch.int32).contiguous(),
            out,
        ):
            return
    offsets = _host_ints(cu_seqlens)
    slots_list = _host_ints(state_slots)
    if len(offsets) != len(slots_list) + 1:
        raise BackendError(
            f"{op}: cu_seqlens length ({len(offsets)}) must equal len(state_slots) + 1"
        )
    for req_idx, slot in enumerate(slots_list):
        start = int(offsets[req_idx])
        stop = int(offsets[req_idx + 1])
        seq_len = stop - start
        if seq_len <= 0:
            continue
        if slot == 0:
            out[start:stop].zero_()
            continue
        seq_x = x[start:stop].float().transpose(0, 1)  # [C, seq_len]
        out[start:stop] = _continue_conv1d(seq_x, conv_state[slot], w_fp32, b_fp32).to(out.dtype)
        # Update conv_state tail to last `kernel_size` inputs (padded on the left if shorter).
        if seq_len >= kernel_size:
            conv_state[slot].copy_(seq_x[:, -kernel_size:].to(conv_state.dtype))
        else:
            merged = torch.cat([conv_state[slot, :, seq_len:].float(), seq_x], dim=-1)
            conv_state[slot].copy_(merged.to(conv_state.dtype))


def _delta_step(
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    decay: torch.Tensor,
    beta_t: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single recurrence step in fp32 for both scalar-per-head GDN and per-channel KDA.

    ``decay`` is ``exp(g)`` with shape ``[B, HV, 1, 1]`` (GDN) or ``[B, HV, K, 1]`` (KDA).
    ``state`` has shape ``[B, HV, K, V]``.
    """
    decayed = state * decay
    kv_mem = (decayed * k_t.unsqueeze(-1)).sum(dim=-2)  # [B, HV, V]
    delta = (v_t - kv_mem) * beta_t.unsqueeze(-1)  # [B, HV, V]
    next_state = decayed + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
    y_t = (next_state * q_t.unsqueeze(-1)).sum(dim=-2)  # [B, HV, V]
    return y_t, next_state


def validate_delta_inputs(
    op: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    state_slots: torch.Tensor,
    out: torch.Tensor,
    *,
    per_channel_g: bool,
) -> tuple[int, int, int, int, int]:
    """Validate GDN/KDA inputs; return ``(rows, k_heads, v_heads, k_dim, v_dim)``."""
    require_compute_dtype(op, "q", q)
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise BackendError(f"{op}: q, k, v must be 3D [N, heads, dim]")
    rows, num_k_heads, k_dim = q.shape
    num_v_heads, v_dim = v.shape[1], v.shape[2]
    require_like(op, "k", k, (rows, num_k_heads, k_dim), q.dtype)
    require_like(op, "v", v, (rows, num_v_heads, v_dim), q.dtype)
    require_like(op, "out", out, (rows, num_v_heads, v_dim), q.dtype)
    if not k_dim or not v_dim:
        raise BackendError(f"{op}: key and value widths must be positive")
    if num_k_heads == 0 or num_v_heads == 0 or num_v_heads % num_k_heads:
        raise BackendError(
            f"{op}: num_v_heads ({num_v_heads}) must be a positive multiple of "
            f"num_k_heads ({num_k_heads})"
        )
    expected_g = (rows, num_v_heads, k_dim) if per_channel_g else (rows, num_v_heads)
    if tuple(g.shape) != expected_g:
        raise BackendError(f"{op}: g must have shape {list(expected_g)}, got {list(g.shape)}")
    if tuple(beta.shape) != (rows, num_v_heads):
        raise BackendError(f"{op}: beta must be [{rows}, {num_v_heads}], got {list(beta.shape)}")
    if ssm_state.ndim != 4 or ssm_state.shape[1:] != (num_v_heads, k_dim, v_dim):
        raise BackendError(
            f"{op}: ssm_state must be [max_slots, {num_v_heads}, {k_dim}, {v_dim}], "
            f"got {list(ssm_state.shape)}"
        )
    require_index_tensor(op, "state_slots", state_slots, ndim=1)
    return rows, num_k_heads, num_v_heads, k_dim, v_dim


_GDN_CHUNK_SIZE = 64


def _gdn_prefill_chunked(
    q_seq: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    g_seq: torch.Tensor,
    beta_seq: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact parallel chunked WY-representation Gated Delta Rule prefill (fp32).

    Replaces the O(L) Python token loop with ceil(L / 64) batched matrix multiplications
    and triangular solves, producing mathematically identical outputs and final state.
    Inputs: ``q_seq, k_seq: [L, HV, K]``, ``v_seq: [L, HV, V]``,
    ``g_seq, beta_seq: [L, HV]``, ``state: [HV, K, V]``.
    """
    seq_len, hv, k_dim = q_seq.shape
    v_dim = v_seq.shape[-1]
    device = q_seq.device
    chunk_size = _GDN_CHUNK_SIZE
    num_chunks = (seq_len + chunk_size - 1) // chunk_size
    padded_len = num_chunks * chunk_size
    pad = padded_len - seq_len

    # Pad tail with zeros (g=0, beta=0, k=0, v=0, q=0 => state is invariant across padding).
    if pad > 0:
        q_p = functional.pad(q_seq, (0, 0, 0, 0, 0, pad))
        k_p = functional.pad(k_seq, (0, 0, 0, 0, 0, pad))
        v_p = functional.pad(v_seq, (0, 0, 0, 0, 0, pad))
        g_p = functional.pad(g_seq, (0, 0, 0, pad))
        b_p = functional.pad(beta_seq, (0, 0, 0, pad))
    else:
        q_p, k_p, v_p, g_p, b_p = q_seq, k_seq, v_seq, g_seq, beta_seq

    # Reshape to [num_chunks, HV, C, D]
    q_c = q_p.view(num_chunks, chunk_size, hv, k_dim).transpose(1, 2)
    k_c = k_p.view(num_chunks, chunk_size, hv, k_dim).transpose(1, 2)
    v_c = v_p.view(num_chunks, chunk_size, hv, v_dim).transpose(1, 2)
    g_c = g_p.view(num_chunks, chunk_size, hv).transpose(1, 2)  # [M, HV, C]
    b_c = b_p.view(num_chunks, chunk_size, hv).transpose(1, 2)  # [M, HV, C]

    g_cum = torch.cumsum(g_c, dim=-1)  # [M, HV, C]
    g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # [M, HV, C, C]

    idx = torch.arange(chunk_size, device=device)
    strict_lower = idx[:, None] > idx[None, :]
    incl_lower = idx[:, None] >= idx[None, :]

    # Zero upper triangle before exp() so masked entries never overflow into NaN.
    decay_strict = torch.exp(g_diff.masked_fill(~strict_lower, 0.0)) * strict_lower
    decay_incl = torch.exp(g_diff.masked_fill(~incl_lower, 0.0)) * incl_lower

    # Unit lower-triangular M = I + L with L_{t,j} = 1_{t>j} * beta_t * exp(G_t - G_j) * (k_t.k_j).
    kk = torch.matmul(k_c, k_c.transpose(-1, -2))  # [M, HV, C, C]
    eye = torch.eye(chunk_size, dtype=torch.float32, device=device)
    mat_m = eye + (b_c.unsqueeze(-1) * decay_strict * kk)

    exp_g_cum = torch.exp(g_cum)  # [M, HV, C]
    rhs_w = (b_c * exp_g_cum).unsqueeze(-1) * k_c  # [M, HV, C, K]
    rhs_u0 = b_c.unsqueeze(-1) * v_c  # [M, HV, C, V]

    # Solve M @ [W, U0] = [rhs_w, rhs_u0] across all chunks in parallel.
    rhs_both = torch.cat([rhs_w, rhs_u0], dim=-1)  # [M, HV, C, K + V]
    sol_both = cast(
        "torch.Tensor",
        torch.linalg.solve_triangular(  # pyright: ignore[reportUnknownMemberType] -- PyTorch stub omits return type for linalg.solve_triangular
            mat_m, rhs_both, upper=False, unitriangular=True
        ),
    )
    w_all = sol_both[..., :k_dim]  # [M, HV, C, K]
    u0_all = sol_both[..., k_dim:]  # [M, HV, C, V]

    # Precompute intra-chunk attention P = tril(exp(G_t - G_j)) * (Q @ K^T) and scaled Q/K.
    p_all = decay_incl * torch.matmul(q_c, k_c.transpose(-1, -2))  # [M, HV, C, C]
    q_scaled = exp_g_cum.unsqueeze(-1) * q_c  # [M, HV, C, K]
    g_last = g_cum[..., -1:]  # [M, HV, 1]
    k_to_end = torch.exp(g_last - g_cum).unsqueeze(-1) * k_c  # [M, HV, C, K]
    chunk_decay = torch.exp(g_last).unsqueeze(-1)  # [M, HV, 1, 1]

    y_chunks = torch.empty((num_chunks, hv, chunk_size, v_dim), dtype=torch.float32, device=device)
    cur_state = state  # [HV, K, V]
    for m in range(num_chunks):
        u_m = u0_all[m] - torch.matmul(w_all[m], cur_state)  # [HV, C, V]
        y_chunks[m] = torch.matmul(q_scaled[m], cur_state) + torch.matmul(p_all[m], u_m)
        cur_state = chunk_decay[m] * cur_state + torch.matmul(k_to_end[m].transpose(-1, -2), u_m)

    y_out = y_chunks.transpose(1, 2).reshape(padded_len, hv, v_dim)[:seq_len]
    return y_out, cur_state


def _delta_recurrence_impl(
    op: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    state_slots: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    is_prefill: bool,
    scale: float | None,
    use_qk_l2norm: bool,
    out: torch.Tensor,
    per_channel_g: bool,
) -> None:
    rows, num_k_heads, num_v_heads, k_dim, v_dim = validate_delta_inputs(
        op, q, k, v, g, beta, ssm_state, state_slots, out, per_channel_g=per_channel_g
    )
    if rows == 0:
        return
    q_scale = (k_dim**-0.5) if scale is None else scale
    if not is_prefill:
        if rows != state_slots.shape[0]:
            raise BackendError(
                f"{op}: decode requires 1 row per slot ({state_slots.shape[0]}), got {rows}"
            )
        if q.is_cuda and ssm_state.dtype == torch.float32 and has_triton():
            from ayaka.ops.backends.triton.linear_attention import launch_delta_decode

            launch_delta_decode(
                q,
                k,
                v,
                g,
                beta,
                ssm_state,
                state_slots,
                out,
                num_k_heads=num_k_heads,
                num_v_heads=num_v_heads,
                k_dim=k_dim,
                v_dim=v_dim,
                scale=float(q_scale),
                use_qk_l2norm=use_qk_l2norm,
                per_channel_g=per_channel_g,
            )
            return

    elif q.is_cuda and not per_channel_g and cu_seqlens.shape[0] == state_slots.shape[0] + 1:
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        if cuda_kernels.is_available() and cuda_kernels.gdn_delta_prefill(
            q,
            k,
            v,
            g,
            beta,
            ssm_state,
            state_slots.to(torch.int32).contiguous(),
            cu_seqlens.to(torch.int32).contiguous(),
            out,
            scale=float(q_scale),
            use_qk_l2norm=use_qk_l2norm,
        ):
            return

    qf = q.float()
    kf = k.float()
    if use_qk_l2norm:
        qf = _l2_normalize(qf)
        kf = _l2_normalize(kf)
    qf = qf * q_scale
    repeat = num_v_heads // num_k_heads
    if repeat > 1:
        qf = qf.repeat_interleave(repeat, dim=1)
        kf = kf.repeat_interleave(repeat, dim=1)
    vf = v.float()
    bf = beta.float()
    gf = g.float()

    if not is_prefill:
        decay_all = torch.exp(gf)
        decay_all = (
            decay_all.unsqueeze(-1) if per_channel_g else decay_all.unsqueeze(-1).unsqueeze(-1)
        )
        slots = state_slots.long()
        state = ssm_state[slots].float()
        y_t, next_state = _delta_step(qf, kf, vf, decay_all, bf, state)
        ssm_state.index_copy_(0, slots, next_state.to(ssm_state.dtype))
        y_t = torch.where((slots > 0)[:, None, None], y_t, 0.0)
        out.copy_(y_t.to(out.dtype))
        return

    require_index_tensor(op, "cu_seqlens", cu_seqlens, ndim=1)
    offsets = _host_ints(cu_seqlens)
    slots_list = _host_ints(state_slots)
    if len(offsets) != len(slots_list) + 1:
        raise BackendError(
            f"{op}: cu_seqlens length ({len(offsets)}) must equal len(state_slots) + 1"
        )
    decay_all: torch.Tensor | None = None
    for req_idx, slot in enumerate(slots_list):
        start = int(offsets[req_idx])
        stop = int(offsets[req_idx + 1])
        seq_len = stop - start
        if seq_len <= 0:
            continue
        if slot == 0:
            out[start:stop].zero_()
            continue
        state = ssm_state[slot].float()  # [HV, K, V]
        if not per_channel_g and seq_len >= 8:
            # Fast exact chunked WY prefill for scalar-per-head GDN.
            # When g <= 0 everywhere (standard GDN), all intra-chunk decay terms are in (0, 1]
            # and never overflow; for positive g, keep total chunk growth bounded.
            g_slice = gf[start:stop]
            if (
                float(g_slice.max().item()) <= 0.0
                or float(g_slice.abs().max().item()) * _GDN_CHUNK_SIZE <= 40.0
            ):
                y_seq, state = _gdn_prefill_chunked(
                    qf[start:stop],
                    kf[start:stop],
                    vf[start:stop],
                    g_slice,
                    bf[start:stop],
                    state,
                )
                out[start:stop].copy_(y_seq.to(out.dtype))
                ssm_state[slot].copy_(state.to(ssm_state.dtype))
                continue
        if decay_all is None:
            decay_all = torch.exp(gf)
            decay_all = (
                decay_all.unsqueeze(-1) if per_channel_g else decay_all.unsqueeze(-1).unsqueeze(-1)
            )
        for t in range(start, stop):
            y_t, state = _delta_step(
                qf[t].unsqueeze(0),
                kf[t].unsqueeze(0),
                vf[t].unsqueeze(0),
                decay_all[t].unsqueeze(0),
                bf[t].unsqueeze(0),
                state.unsqueeze(0),
            )
            state = state.squeeze(0)
            out[t].copy_(y_t.squeeze(0).to(out.dtype))
        ssm_state[slot].copy_(state.to(ssm_state.dtype))


def gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    state_slots: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    is_prefill: bool,
    scale: float | None,
    use_qk_l2norm: bool,
    out: torch.Tensor,
) -> None:
    _delta_recurrence_impl(
        "linear_attention.gated_delta_rule",
        q,
        k,
        v,
        g,
        beta,
        ssm_state,
        state_slots,
        cu_seqlens,
        is_prefill=is_prefill,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        out=out,
        per_channel_g=False,
    )


def kda_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    state_slots: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    is_prefill: bool,
    scale: float | None,
    use_qk_l2norm: bool,
    out: torch.Tensor,
) -> None:
    _delta_recurrence_impl(
        "linear_attention.kda_recurrence",
        q,
        k,
        v,
        g,
        beta,
        ssm_state,
        state_slots,
        cu_seqlens,
        is_prefill=is_prefill,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        out=out,
        per_channel_g=True,
    )


def gated_delta_verify_factor(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    state_slots: torch.Tensor,
    cu_seqlens: torch.Tensor,
    parent_idx: torch.Tensor | None,
    stash_u: torch.Tensor,
    stash_k: torch.Tensor,
    stash_g_cum: torch.Tensor,
    stash_g: torch.Tensor,
    *,
    scale: float | None,
    use_qk_l2norm: bool,
    out: torch.Tensor,
) -> None:
    """Varlen GDN speculative verify using fp32 factor buffer without mutating ``ssm_state``."""
    op = "linear_attention.gated_delta_verify_factor"
    rows, num_k_heads, num_v_heads, k_dim, _v_dim = validate_delta_inputs(
        op, q, k, v, g, beta, ssm_state, state_slots, out, per_channel_g=False
    )
    if rows == 0:
        return
    eff_scale = (k_dim**-0.5) if scale is None else float(scale)

    if q.is_cuda:
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        if cuda_kernels.is_available():
            try:
                cuda_kernels.gdn_verify_factor(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    ssm_state,
                    state_slots.to(torch.int32),
                    cu_seqlens.to(torch.int32),
                    parent_idx.to(torch.int32) if parent_idx is not None else None,
                    stash_u,
                    stash_k,
                    stash_g_cum,
                    stash_g,
                    out,
                    scale=eff_scale,
                    use_qk_l2norm=use_qk_l2norm,
                )
                return
            except BackendError:
                pass

    # Pure-PyTorch reference implementation (handles both chain and arbitrary tree parent_idx).
    repeat = num_v_heads // num_k_heads
    q_f = q.float()
    k_f = k.float()
    if use_qk_l2norm:
        q_f = _l2_normalize(q_f)
        k_f = _l2_normalize(k_f)
    q_f = q_f * eff_scale
    if repeat > 1:
        q_f = q_f.repeat_interleave(repeat, dim=1)
        k_f = k_f.repeat_interleave(repeat, dim=1)
    v_f = v.float()
    g_f = g.float()
    b_f = beta.float()

    offsets = _host_ints(cu_seqlens)
    slots_list = _host_ints(state_slots)
    parents_list = _host_ints(parent_idx) if parent_idx is not None else None

    for req_idx, slot in enumerate(slots_list):
        start, stop = offsets[req_idx], offsets[req_idx + 1]
        seq_len = stop - start
        if seq_len <= 0:
            continue
        if slot <= 0:
            out[start:stop].zero_()
            continue
        s0 = ssm_state[slot].float()  # [HV, K, V] -- read-only!
        node_states: list[torch.Tensor] = []
        node_g_cum: list[torch.Tensor] = []
        for i in range(seq_len):
            row = start + i
            p_local = parents_list[row] if parents_list is not None else (i - 1)
            prev_s = s0 if p_local < 0 else node_states[p_local]
            g_i = g_f[row]  # [HV]
            g_cum_i = g_i if p_local < 0 else (node_g_cum[p_local] + g_i)
            decay = torch.exp(g_i).view(num_v_heads, 1, 1)
            decayed = prev_s * decay
            k_i = k_f[row]  # [HV, K]
            kv_mem = (decayed * k_i.unsqueeze(-1)).sum(dim=-2)  # [HV, V]
            u_i = (v_f[row] - kv_mem) * b_f[row].unsqueeze(-1)  # [HV, V]
            next_s = decayed + k_i.unsqueeze(-1) * u_i.unsqueeze(-2)
            y_i = (next_s * q_f[row].unsqueeze(-1)).sum(dim=-2)  # [HV, V]

            stash_u[row].copy_(u_i)
            stash_k[row].copy_(k_i)
            stash_g_cum[row].copy_(g_cum_i)
            stash_g[row].copy_(g_i)
            out[row].copy_(y_i.to(out.dtype))
            node_states.append(next_s)
            node_g_cum.append(g_cum_i)


def gated_delta_commit_factors(
    ssm_state: torch.Tensor,
    state_slots: torch.Tensor,
    accepted_counts: torch.Tensor,
    accepted_rows: torch.Tensor,
    stash_u: torch.Tensor,
    stash_k: torch.Tensor,
    stash_g_cum: torch.Tensor,
    stash_g: torch.Tensor,
    *,
    mode: GDNCommitMode = "replay",
) -> None:
    """Commit accepted verify path from factor buffer into live ``ssm_state``."""
    mode_code = 0 if mode == "replay" else 1
    if ssm_state.is_cuda:
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        if cuda_kernels.is_available():
            try:
                cuda_kernels.gdn_commit_factors(
                    ssm_state,
                    state_slots.to(torch.int32),
                    accepted_counts.to(torch.int32),
                    accepted_rows.to(torch.int32),
                    stash_u,
                    stash_k,
                    stash_g_cum,
                    stash_g,
                    mode=mode_code,
                )
                return
            except BackendError:
                pass

    slots_list = _host_ints(state_slots)
    counts_list = _host_ints(accepted_counts)
    num_v_heads = int(ssm_state.shape[1])
    for req_idx, (slot, m) in enumerate(zip(slots_list, counts_list, strict=True)):
        if slot <= 0 or m <= 0:
            continue
        rows = _host_ints(accepted_rows[req_idx, :m])
        state = ssm_state[slot].float()
        if mode == "replay":
            for row in rows:
                dec = torch.exp(stash_g[row]).view(num_v_heads, 1, 1)
                state = state * dec + stash_k[row].unsqueeze(-1) * stash_u[row].unsqueeze(-2)
        else:
            g_last = stash_g_cum[rows[-1]]
            state = state * torch.exp(g_last).view(num_v_heads, 1, 1)
            for row in rows:
                w = torch.exp(g_last - stash_g_cum[row]).view(num_v_heads, 1, 1)
                state = state + w * (stash_k[row].unsqueeze(-1) * stash_u[row].unsqueeze(-2))
        ssm_state[slot].copy_(state.to(ssm_state.dtype))


def causal_conv1d_verify(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    state_slots: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    stash_x: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Convolve speculative windows; ``stash_x`` keeps their inputs, ``conv_state`` stays."""
    op = "linear_attention.causal_conv1d_verify"
    w2, rows, conv_dim, _ = validate_conv1d_inputs(
        op, x, weight, conv_state, state_slots, out, None
    )
    if stash_x.ndim != 2 or stash_x.shape[0] < rows or stash_x.shape[1] != conv_dim:
        raise BackendError(
            f"{op}: stash_x must be [>= {rows}, {conv_dim}], got {list(stash_x.shape)}"
        )
    require_index_tensor(op, "cu_seqlens", cu_seqlens, ndim=1)
    if rows == 0:
        return
    if x.is_cuda:
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        if cuda_kernels.is_available() and cuda_kernels.gdn_conv_verify(
            x, w2, conv_state, state_slots, cu_seqlens, stash_x, out
        ):
            return
    weight_f = w2.float()
    offsets = _host_ints(cu_seqlens)
    for index, slot in enumerate(_host_ints(state_slots)):
        start, stop = offsets[index], offsets[index + 1]
        if stop <= start:
            continue
        if slot <= 0:
            out[start:stop].zero_()
            continue
        stash_x[start:stop].copy_(x[start:stop])
        seq_x = x[start:stop].float().transpose(0, 1)
        out[start:stop] = _continue_conv1d(seq_x, conv_state[slot], weight_f, None).to(out.dtype)


def causal_conv1d_commit(
    conv_state: torch.Tensor,
    state_slots: torch.Tensor,
    accepted_counts: torch.Tensor,
    accepted_rows: torch.Tensor,
    stash_x: torch.Tensor,
) -> None:
    """Shift the accepted rows of a verified window from ``stash_x`` into ``conv_state``."""
    if conv_state.is_cuda:
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        if cuda_kernels.is_available() and cuda_kernels.gdn_conv_commit(
            conv_state, state_slots, accepted_counts, accepted_rows, stash_x
        ):
            return
    kernel_size = int(conv_state.shape[2])
    counts = _host_ints(accepted_counts)
    for index, (slot, count) in enumerate(zip(_host_ints(state_slots), counts, strict=True)):
        if slot <= 0 or count <= 0:
            continue
        newest = accepted_rows[index, max(0, count - kernel_size) : count].long()
        tail = stash_x[newest].transpose(0, 1).to(conv_state.dtype)
        kept = conv_state[slot, :, int(tail.shape[1]) :]
        conv_state[slot].copy_(torch.cat([kept, tail], dim=-1))


def verify_graph_safe() -> bool:
    """Whether the native kernels, which read the step's layout on the device, are there."""
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    return cuda_kernels.is_available() and cuda_kernels.has_gdn_verify()


class GatedDeltaFactors(NamedTuple):
    """Per-token updates that allow later replay of an accepted prefix."""

    keys: torch.Tensor
    updates: torch.Tensor
    decay: torch.Tensor
    slots: tuple[int, ...]
    offsets: tuple[int, ...]


def gated_delta_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    state_slots: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: float | None = None,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, GatedDeltaFactors]:
    """Evaluate linear draft chains, leaving all live slots untouched.

    Slot zero is padding. Empty chains are permitted. Offsets must cover all
    rows and active slots must be distinct. The scratch contains no full
    per-token state snapshots.
    """
    op = "linear_attention.gated_delta_verify"
    output = torch.zeros_like(v)
    rows, key_heads, value_heads, key_width, _ = validate_delta_inputs(
        op, q, k, v, g, beta, ssm_state, state_slots, output, per_channel_g=False
    )
    require_index_tensor(op, "cu_seqlens", cu_seqlens, ndim=1)
    offsets = tuple(_host_ints(cu_seqlens))
    slots = tuple(_host_ints(state_slots))
    if (
        len(offsets) != len(slots) + 1
        or offsets[0] != 0
        or offsets[-1] != rows
        or any(start > stop for start, stop in itertools.pairwise(offsets))
    ):
        raise BackendError(f"{op}: offsets must partition all draft rows")
    if any(slot < 0 or slot >= ssm_state.shape[0] for slot in slots):
        raise BackendError(f"{op}: slot outside the state pool")
    active = [slot for slot in slots if slot]
    if len(set(active)) != len(active):
        raise BackendError(f"{op}: duplicate active slot")
    queries = q.float()
    keys = k.float()
    if use_qk_l2norm:
        queries = _l2_normalize(queries)
        keys = _l2_normalize(keys)
    queries = queries * (key_width**-0.5 if scale is None else scale)
    repeat = value_heads // key_heads
    keys = keys.repeat_interleave(repeat, dim=1)
    queries = queries.repeat_interleave(repeat, dim=1)
    decay = torch.exp(g.float())
    updates = torch.zeros_like(v, dtype=torch.float32)
    for request, slot in enumerate(slots):
        if slot == 0:
            continue
        state = ssm_state[slot].float()
        for row in range(offsets[request], offsets[request + 1]):
            decayed = state * decay[row, :, None, None]
            key = keys[row].unsqueeze(-1)
            prediction = (decayed * key).sum(dim=-2)
            update = (v[row].float() - prediction) * beta[row].float().unsqueeze(-1)
            updates[row].copy_(update)
            state = decayed + key * update.unsqueeze(-2)
            output[row].copy_((state * queries[row].unsqueeze(-1)).sum(dim=-2))
    return output, GatedDeltaFactors(keys, updates, decay, slots, offsets)


class LinearVerifyScratch:
    """Single-use Torch reference for resolving or discarding verified chains.

    Callers serialize access to the state pool. Keep one snapshot per active
    request so stale results cannot overwrite a newer state, even in inference
    mode where tensor version counters are unavailable.
    """

    def __init__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        ssm_state: torch.Tensor,
        state_slots: torch.Tensor,
        cu_seqlens: torch.Tensor,
        *,
        scale: float | None = None,
        use_qk_l2norm: bool = True,
        slot_generations: list[int] | None = None,
    ) -> None:
        # Supply the allocator's live list if slots may be recycled before resolution.
        # Otherwise the caller must pin the slots through commit or discard.
        if slot_generations is not None and len(slot_generations) != ssm_state.shape[0]:
            raise BackendError("expected one generation per state slot")
        self._generations = slot_generations
        self.output, self._factors = gated_delta_verify(
            q,
            k,
            v,
            g,
            beta,
            ssm_state,
            state_slots,
            cu_seqlens,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
        )
        self._pool = ssm_state
        self._initial = {slot: ssm_state[slot].clone() for slot in self._factors.slots if slot}
        self._epochs = (
            {slot: slot_generations[slot] for slot in self._initial}
            if slot_generations is not None
            else {}
        )
        self._finished = False

    def _check_open(self) -> None:
        if self._finished:
            raise BackendError("draft verification has already been resolved")

    def discard(self) -> None:
        """Reject every draft without writing to the state pool."""
        self._check_open()
        self._finished = True
        self._initial.clear()
        self._epochs.clear()
        self._generations = None

    def commit(self, accepted: tuple[int, ...]) -> None:
        """Replay the requested prefix for each chain after validating the whole batch."""
        self._check_open()
        factors = self._factors
        if len(accepted) != len(factors.slots):
            raise BackendError("expected one accepted count per chain")
        pending: dict[int, torch.Tensor] = {}
        for index, (slot, count) in enumerate(zip(factors.slots, accepted, strict=True)):
            start = factors.offsets[index]
            length = factors.offsets[index + 1] - start
            if type(count) is not int or not 0 <= count <= length or (not slot and count):
                raise BackendError("invalid accepted prefix length")
            if count == 0:
                continue
            if self._generations is not None and (
                slot >= len(self._generations) or self._generations[slot] != self._epochs[slot]
            ):
                raise BackendError("recurrent slot generation changed after verification")
            if not torch.equal(self._initial[slot], self._pool[slot]):
                raise BackendError("recurrent state changed after verification")
            state = self._initial[slot].float()
            for row in range(start, start + count):
                state = state * factors.decay[row, :, None, None] + factors.keys[row].unsqueeze(
                    -1
                ) * factors.updates[row].unsqueeze(-2)
            pending[slot] = state
        for slot, state in pending.items():
            self._pool[slot].copy_(state)
        self.discard()
