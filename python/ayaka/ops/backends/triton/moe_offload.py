# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportInvalidTypeForm=false, reportUnknownParameterType=false, reportMissingParameterType=false
# Triton DSL specializes pointer and tl.constexpr arguments at compile time.
"""Zero-copy indexed-expert Triton kernels for paged MoE offload (FP8 128x128 & BF16/FP16).

Reads ``gate_up[slot]`` and ``down[slot]`` directly by slot index without gathering
weight copies into VRAM, fusing ``gate``, ``up``, and ``silu(gate) * up`` in one pass.
"""

from __future__ import annotations

from functools import cache
from importlib import import_module
from typing import Any

import torch

from ayaka.ops.backends.torch.fp8_gemm import device_compute_capability
from ayaka.ops.backends.triton._e4m3 import e4m3_decoder, e4m3_weight

__all__ = ["indexed_moe_available", "triton_indexed_moe_rows"]

tl: Any = None
_decode_weight: Any = None


def _indexed_gate_up_silu_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    token_ids_ptr,
    slot_ids_ptr,
    out_ptr,
    xs0,
    ws0,
    ws1,
    ss0,
    ss1,
    os0,
    hidden_dim: tl.constexpr,
    inner_dim: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    is_fp8: tl.constexpr,
) -> None:
    route = tl.program_id(0)
    n_pid = tl.program_id(1)
    tok = tl.load(token_ids_ptr + route).to(tl.int64)
    slot = tl.load(slot_ids_ptr + route).to(tl.int64)

    n_offs = n_pid * block_n + tl.arange(0, block_n)
    k_offs = tl.arange(0, block_k)
    n_blk_g = (n_pid * block_n) // 128
    n_blk_u = (inner_dim + n_pid * block_n) // 128

    acc_g = tl.zeros((block_n,), dtype=tl.float32)
    acc_u = tl.zeros((block_n,), dtype=tl.float32)

    x_base = x_ptr + tok * xs0
    w_base_g = w_ptr + slot * ws0 + n_offs[:, None] * ws1
    w_base_u = w_ptr + slot * ws0 + (inner_dim + n_offs[:, None]) * ws1

    for k_blk in range(0, hidden_dim // block_k):
        k_col = k_blk * block_k + k_offs
        x_val = tl.load(x_base + k_col).to(tl.float32)
        wg = _decode_weight(tl.load(w_base_g + k_col[None, :])).to(tl.float32)
        wu = _decode_weight(tl.load(w_base_u + k_col[None, :])).to(tl.float32)
        if is_fp8:
            sg = tl.load(s_ptr + slot * ss0 + n_blk_g * ss1 + k_blk)
            su = tl.load(s_ptr + slot * ss0 + n_blk_u * ss1 + k_blk)
            acc_g += tl.sum(wg * x_val[None, :], axis=1) * sg
            acc_u += tl.sum(wu * x_val[None, :], axis=1) * su
        else:
            acc_g += tl.sum(wg * x_val[None, :], axis=1)
            acc_u += tl.sum(wu * x_val[None, :], axis=1)

    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(out_ptr + route * os0 + n_offs, act)


def _indexed_down_kernel(
    act_ptr,
    w_ptr,
    s_ptr,
    slot_ids_ptr,
    out_ptr,
    as0,
    ws0,
    ws1,
    ss0,
    ss1,
    os0,
    inner_dim: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    is_fp8: tl.constexpr,
) -> None:
    route = tl.program_id(0)
    n_pid = tl.program_id(1)
    slot = tl.load(slot_ids_ptr + route).to(tl.int64)

    n_offs = n_pid * block_n + tl.arange(0, block_n)
    k_offs = tl.arange(0, block_k)
    n_blk = (n_pid * block_n) // 128

    acc = tl.zeros((block_n,), dtype=tl.float32)
    a_base = act_ptr + route * as0
    w_base = w_ptr + slot * ws0 + n_offs[:, None] * ws1

    for k_blk in range(0, inner_dim // block_k):
        k_col = k_blk * block_k + k_offs
        a_val = tl.load(a_base + k_col).to(tl.float32)
        w = _decode_weight(tl.load(w_base + k_col[None, :])).to(tl.float32)
        if is_fp8:
            sc = tl.load(s_ptr + slot * ss0 + n_blk * ss1 + k_blk)
            acc += tl.sum(w * a_val[None, :], axis=1) * sc
        else:
            acc += tl.sum(w * a_val[None, :], axis=1)

    tl.store(out_ptr + route * os0 + n_offs, acc)


@cache
def _kernels() -> tuple[Any, Any]:
    global tl, _decode_weight
    triton = import_module("triton")
    tl = import_module("triton.language")
    _decode_weight = e4m3_decoder()
    return triton.jit(_indexed_gate_up_silu_kernel), triton.jit(_indexed_down_kernel)


def indexed_moe_available(device: torch.device) -> bool:
    """Whether :func:`triton_indexed_moe_rows` can read FP8 experts on ``device``."""
    capability = device_compute_capability(device)
    if capability is None or capability < (8, 0):
        return False
    try:
        _kernels()
    except ImportError:
        return False
    return True


def _inner2d_contiguous(t: torch.Tensor) -> bool:
    return t.ndim == 3 and t.stride(2) == 1 and t.stride(1) == t.shape[2]


def triton_indexed_moe_rows(
    rows: torch.Tensor,
    token_ids: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    slots: torch.Tensor,
    *,
    gate_up_scale: torch.Tensor | None = None,
    down_scale: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Zero-copy indexed expert MLP over ``gate_up[slot]`` / ``down[slot]``.

    Returns ``None`` if inputs do not meet alignment/device constraints (caller falls back).
    """
    is_fp8 = gate_up.dtype == torch.float8_e4m3fn
    hidden = rows.shape[1]
    inner = down.shape[2]
    num_routes = int(slots.numel())
    if (
        not rows.is_cuda
        or num_routes == 0
        or hidden % 128
        or inner % 128
        or not rows.is_contiguous()
        or not _inner2d_contiguous(gate_up)
        or not _inner2d_contiguous(down)
        or (
            is_fp8
            and (
                gate_up_scale is None
                or down_scale is None
                or not _inner2d_contiguous(gate_up_scale)
                or not _inner2d_contiguous(down_scale)
            )
        )
    ):
        return None
    if is_fp8 and not indexed_moe_available(rows.device):
        return None
    try:
        gu_kernel, dn_kernel = _kernels()
    except ImportError:
        return None

    act = torch.empty((num_routes, inner), dtype=rows.dtype, device=rows.device)
    out = torch.empty((num_routes, hidden), dtype=rows.dtype, device=rows.device)
    if (
        is_fp8
        and gate_up_scale is not None
        and down_scale is not None
        and rows.dtype in (torch.bfloat16, torch.float16)
    ):
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        if cuda_kernels.fp8_indexed_moe(
            rows, token_ids, gate_up, down, slots, gate_up_scale, down_scale, act, out
        ):
            return out
    if not is_fp8 and gate_up.dtype == rows.dtype and down.dtype == rows.dtype:
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        if cuda_kernels.float_indexed_moe(rows, token_ids, gate_up, down, slots, act, out):
            return out
    gu_s = gate_up_scale if gate_up_scale is not None else rows
    dn_s = down_scale if down_scale is not None else rows
    gu_ss0 = gu_s.stride(0) if gate_up_scale is not None else 0
    gu_ss1 = gu_s.stride(1) if gate_up_scale is not None else 0
    dn_ss0 = dn_s.stride(0) if down_scale is not None else 0
    dn_ss1 = dn_s.stride(1) if down_scale is not None else 0
    gate_up, down = e4m3_weight(gate_up), e4m3_weight(down)

    block_n = 64
    with torch.cuda.device(rows.device):
        gu_kernel[(num_routes, inner // block_n)](
            rows,
            gate_up,
            gu_s,
            token_ids,
            slots,
            act,
            rows.stride(0),
            gate_up.stride(0),
            gate_up.stride(1),
            gu_ss0,
            gu_ss1,
            act.stride(0),
            hidden_dim=hidden,
            inner_dim=inner,
            block_n=block_n,
            block_k=128,
            is_fp8=is_fp8,
            num_warps=4,
        )
        dn_kernel[(num_routes, hidden // block_n)](
            act,
            down,
            dn_s,
            slots,
            out,
            act.stride(0),
            down.stride(0),
            down.stride(1),
            dn_ss0,
            dn_ss1,
            out.stride(0),
            inner_dim=inner,
            block_n=block_n,
            block_k=128,
            is_fp8=is_fp8,
            num_warps=4,
        )
    return out
