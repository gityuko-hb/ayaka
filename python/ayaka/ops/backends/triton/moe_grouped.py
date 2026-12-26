# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportInvalidTypeForm=false, reportUnknownParameterType=false, reportMissingParameterType=false
# Triton DSL specializes pointer and tl.constexpr arguments at compile time.
"""Block-FP8 experts over many rows in two kernel launches, for the prefill of paged experts.

The rows are grouped by expert and cut into tiles of at most :data:`TILE_ROWS` rows of one expert.
Every tile multiplies its rows with the expert's weights where they lie in the pool, so a prefill
launches two kernels for a whole group of experts instead of a handful for each of them, and never
dequantizes a copy of a weight.
"""

from __future__ import annotations

from functools import cache
from importlib import import_module
from typing import Any, Final

import torch

from ayaka.ops.backends.torch.fp8_gemm import device_compute_capability
from ayaka.ops.backends.triton._e4m3 import e4m3_decoder, e4m3_weight

__all__ = ["TILE_ROWS", "grouped_fp8_moe_rows"]

#: Rows one kernel program multiplies with one expert.
TILE_ROWS: Final = 32

tl: Any = None
_decode_weight: Any = None


def _grouped_gate_up_silu_kernel(
    x_ptr,
    tokens_ptr,
    w_ptr,
    s_ptr,
    tiles_ptr,
    out_ptr,
    ws0,
    ss0,
    hidden_dim: tl.constexpr,
    inner_dim: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
):
    tile = tl.program_id(0)
    n_pid = tl.program_id(1)
    slot = tl.load(tiles_ptr + tile * 3).to(tl.int64)
    start = tl.load(tiles_ptr + tile * 3 + 1)
    count = tl.load(tiles_ptr + tile * 3 + 2)
    m = tl.arange(0, block_m)
    n = n_pid * block_n + tl.arange(0, block_n)
    k = tl.arange(0, 128)
    live = m < count
    token = tl.load(tokens_ptr + start + m, mask=live, other=0).to(tl.int64)
    blocks = hidden_dim // 128
    w_gate = w_ptr + slot * ws0 + n[:, None].to(tl.int64) * hidden_dim
    w_up = w_gate + inner_dim * hidden_dim
    s_gate = s_ptr + slot * ss0 + (n_pid * block_n // 128) * blocks
    s_up = s_gate + (inner_dim // 128) * blocks
    gate = tl.zeros((block_m, block_n), dtype=tl.float32)
    up = tl.zeros((block_m, block_n), dtype=tl.float32)
    for b in range(0, blocks):
        col = b * 128 + k
        x = tl.load(x_ptr + token[:, None] * hidden_dim + col[None, :], live[:, None], other=0.0)
        wg = _decode_weight(tl.load(w_gate + col[None, :])).to(x.dtype)
        wu = _decode_weight(tl.load(w_up + col[None, :])).to(x.dtype)
        gate += tl.dot(x, tl.trans(wg)) * tl.load(s_gate + b)
        up += tl.dot(x, tl.trans(wu)) * tl.load(s_up + b)
    act = gate * tl.sigmoid(gate) * up
    row = (start + m)[:, None].to(tl.int64)
    tl.store(out_ptr + row * inner_dim + n[None, :], act, mask=live[:, None])


def _grouped_down_kernel(
    act_ptr,
    w_ptr,
    s_ptr,
    tiles_ptr,
    out_ptr,
    ws0,
    ss0,
    hidden_dim: tl.constexpr,
    inner_dim: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
):
    tile = tl.program_id(0)
    n_pid = tl.program_id(1)
    slot = tl.load(tiles_ptr + tile * 3).to(tl.int64)
    start = tl.load(tiles_ptr + tile * 3 + 1)
    count = tl.load(tiles_ptr + tile * 3 + 2)
    m = tl.arange(0, block_m)
    n = n_pid * block_n + tl.arange(0, block_n)
    k = tl.arange(0, 128)
    live = m < count
    row = (start + m)[:, None].to(tl.int64)
    blocks = inner_dim // 128
    w_base = w_ptr + slot * ws0 + n[:, None].to(tl.int64) * inner_dim
    s_base = s_ptr + slot * ss0 + (n_pid * block_n // 128) * blocks
    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    for b in range(0, blocks):
        col = b * 128 + k
        act = tl.load(act_ptr + row * inner_dim + col[None, :], mask=live[:, None], other=0.0)
        w = _decode_weight(tl.load(w_base + col[None, :])).to(act.dtype)
        acc += tl.dot(act, tl.trans(w)) * tl.load(s_base + b)
    tl.store(out_ptr + row * hidden_dim + n[None, :], acc, mask=live[:, None])


@cache
def _kernels() -> tuple[Any, Any]:
    global tl, _decode_weight
    triton = import_module("triton")
    tl = import_module("triton.language")
    _decode_weight = e4m3_decoder()
    return triton.jit(_grouped_gate_up_silu_kernel), triton.jit(_grouped_down_kernel)


def _inner2d_contiguous(t: torch.Tensor) -> bool:
    return t.ndim == 3 and t.stride(2) == 1 and t.stride(1) == t.shape[2]


def grouped_fp8_moe_rows(
    rows: torch.Tensor,
    tokens: torch.Tensor,
    tiles: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_scale: torch.Tensor,
) -> torch.Tensor | None:
    """``down[slot] @ (silu(gate) * up)`` of ``rows[tokens]``, tile by tile, in ``tokens`` order.

    Args:
        rows: ``[rows, hidden]`` in FP16 or BF16.
        tokens: ``[routes]`` int32, the row of every route, grouped by expert.
        tiles: ``[tiles, 3]`` int32: slot, first route and number of routes, at most
            :data:`TILE_ROWS`; the routes of a tile are consecutive.
        gate_up: ``[slots, 2 * inner, hidden]`` FP8.
        down: ``[slots, hidden, inner]`` FP8.
        gate_up_scale: ``[slots, 2 * inner / 128, hidden / 128]`` float32.
        down_scale: ``[slots, hidden / 128, inner / 128]`` float32.

    Returns:
        ``[routes, hidden]``, or ``None`` when the kernels do not support the inputs.
    """
    hidden, inner = rows.shape[1], down.shape[2]
    weights = (gate_up, down, gate_up_scale, down_scale)
    capability = device_compute_capability(rows.device)
    if (
        not rows.is_cuda
        or rows.dtype not in (torch.float16, torch.bfloat16)
        or gate_up.dtype != torch.float8_e4m3fn
        or hidden % 128
        or inner % 128
        or not rows.is_contiguous()
        or not all(_inner2d_contiguous(tensor) for tensor in weights)
        or capability is None
        or capability < (8, 0)
    ):
        return None
    try:
        gate_up_kernel, down_kernel = _kernels()
    except ImportError:
        return None
    routes, count = int(tokens.shape[0]), int(tiles.shape[0])
    act = torch.empty((routes, inner), dtype=rows.dtype, device=rows.device)
    out = torch.empty((routes, hidden), dtype=rows.dtype, device=rows.device)
    if count == 0:
        return out
    gate_up, down = e4m3_weight(gate_up), e4m3_weight(down)
    block_n = 64
    with torch.cuda.device(rows.device):
        gate_up_kernel[(count, inner // block_n)](
            rows,
            tokens,
            gate_up,
            gate_up_scale,
            tiles,
            act,
            gate_up.stride(0),
            gate_up_scale.stride(0),
            hidden_dim=hidden,
            inner_dim=inner,
            block_m=TILE_ROWS,
            block_n=block_n,
            num_warps=4,
        )
        down_kernel[(count, hidden // block_n)](
            act,
            down,
            down_scale,
            tiles,
            out,
            down.stride(0),
            down_scale.stride(0),
            hidden_dim=hidden,
            inner_dim=inner,
            block_m=TILE_ROWS,
            block_n=block_n,
            num_warps=4,
        )
    return out
