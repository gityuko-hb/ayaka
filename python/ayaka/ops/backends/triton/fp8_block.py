# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportMissingParameterType=false, reportInvalidTypeForm=false
# Triton 3.8 kernel DSL has no bundled stubs and requires ``tl.constexpr`` type forms.
"""Triton kernels for 128x128 block-scaled FP8 GEMM and Ampere W8A16 weight-only FP8 GEMM.

Decode (``M <= 16``) is memory-bandwidth bound, so it keeps activations in the 16-bit compute
dtype and multiplies each 128-wide partial dot product by its single block scale (zero
activation quantization error and zero extra kernel launch). Prefill (``M > 16``) uses native
FP8 Tensor Core ``tl.dot`` with in-register per-128-group dynamic activation scaling on
``sm_89``+, and W8A16 tiled ``tl.dot`` on ``sm_80`` / ``sm_86``.

All kernels allocate zero temporary tensors and perform zero CPU-GPU synchronization, so they
capture and replay cleanly inside CUDA graphs.
"""

from __future__ import annotations

import functools
import warnings
from typing import Any, Final

import torch

from ayaka.ops.backends.torch.fp8_gemm import device_compute_capability, has_triton
from ayaka.utils.dtypes import FP8_E4M3_MAX

__all__ = [
    "can_use_triton_block_fp8",
    "can_use_triton_w8a16",
    "triton_block_fp8_linear",
    "triton_w8a16_rowwise_linear",
]

_FP8_MIN_EPS: Final[float] = 1.0e-12
_POWER_OF_TWO_BLOCKS: Final = frozenset({16, 32, 64, 128, 256})

# Populated lazily by `_kernels()` so importing this module never imports `triton`.
tl: Any = None
_decode_weight: Any = None


def _decode_e4m3fn(values):
    # Triton rejects even an E4M3FN pointer on Ampere. Keep native loads on newer GPUs.
    if values.dtype == tl.uint8:
        # Align the three mantissa bits with FP16. The exponent bias changes from
        # 7 to 15, so multiplying by 2**8 also restores subnormals exactly.
        raw = values.to(tl.int32)
        magnitude = raw & 0x7F
        bits = ((raw & 0x80) << 8) | (magnitude << 7)
        # Both signed encodings with exponent 15 and mantissa 7 denote NaN.
        bits = tl.where(magnitude == 0x7F, 0x7E00, bits)
        return bits.to(tl.uint16).to(tl.float16, bitcast=True) * 256.0
    else:
        return values


def _block_fp8_gemv_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    out_ptr,
    n_dim,
    k_dim,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_sn,
    stride_sk,
    stride_b,
    stride_on,
    has_bias: tl.constexpr,
    block_n: tl.constexpr,
    group_n: tl.constexpr,
    group_k: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    mask_n = offs_n < n_dim
    scale_row = (pid_n * block_n) // group_n

    acc = tl.zeros((block_n,), dtype=tl.float32)
    num_k = tl.cdiv(k_dim, group_k)
    for kb in range(0, num_k):
        offs_k = kb * group_k + tl.arange(0, group_k)
        mask_k = offs_k < k_dim
        x_vec = tl.load(x_ptr + offs_k * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
        w_tile = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        w_tile = _decode_weight(w_tile).to(tl.float32)
        s = tl.load(s_ptr + scale_row * stride_sn + kb * stride_sk).to(tl.float32)
        acc += tl.sum(w_tile * x_vec[None, :], axis=1) * s

    if has_bias:
        acc += tl.load(bias_ptr + offs_n * stride_b, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs_n * stride_on, acc.to(out_ptr.dtype.element_ty), mask=mask_n)


def _block_fp8_w8a16_gemm_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    out_ptr,
    m_dim,
    n_dim,
    k_dim,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_sn,
    stride_sk,
    stride_b,
    stride_om,
    stride_on,
    has_bias: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    group_n: tl.constexpr,
    group_k: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * block_m + tl.arange(0, block_m)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    mask_m = offs_m < m_dim
    mask_n = offs_n < n_dim
    scale_row = (pid_n * block_n) // group_n

    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    for k_start in range(0, k_dim, block_k):
        offs_k = k_start + tl.arange(0, block_k)
        mask_k = offs_k < k_dim
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        w_tile = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        w_tile = _decode_weight(w_tile).to(x_tile.dtype)
        kb = k_start // group_k
        s = tl.load(s_ptr + scale_row * stride_sn + kb * stride_sk).to(tl.float32)
        acc += tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32) * s

    if has_bias:
        b = tl.load(bias_ptr + offs_n * stride_b, mask=mask_n, other=0.0).to(tl.float32)
        acc += b[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _block_fp8_prefill_fp8dot_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    out_ptr,
    m_dim,
    n_dim,
    k_dim,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_sn,
    stride_sk,
    stride_b,
    stride_om,
    stride_on,
    has_bias: tl.constexpr,
    fp8_max: tl.constexpr,
    eps: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    group_n: tl.constexpr,
    group_k: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * block_m + tl.arange(0, block_m)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    mask_m = offs_m < m_dim
    mask_n = offs_n < n_dim
    scale_row = (pid_n * block_n) // group_n

    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    for k_start in range(0, k_dim, block_k):
        offs_k = k_start + tl.arange(0, block_k)
        mask_k = offs_k < k_dim
        x_f32 = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        amax = tl.max(tl.abs(x_f32), axis=1)
        x_scale = tl.maximum(amax / fp8_max, eps)
        x_q = tl.clamp(x_f32 / x_scale[:, None], -fp8_max, fp8_max).to(tl.float8e4nv)
        w_q = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        kb = k_start // group_k
        w_scale = tl.load(s_ptr + scale_row * stride_sn + kb * stride_sk).to(tl.float32)
        acc += tl.dot(x_q, tl.trans(w_q), out_dtype=tl.float32) * (x_scale[:, None] * w_scale)

    if has_bias:
        b = tl.load(bias_ptr + offs_n * stride_b, mask=mask_n, other=0.0).to(tl.float32)
        acc += b[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _rowwise_w8a16_gemv_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    out_ptr,
    n_dim,
    k_dim,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_sn,
    stride_b,
    stride_on,
    has_bias: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    mask_n = offs_n < n_dim
    acc = tl.zeros((block_n,), dtype=tl.float32)
    for k_start in range(0, k_dim, block_k):
        offs_k = k_start + tl.arange(0, block_k)
        mask_k = offs_k < k_dim
        x_vec = tl.load(x_ptr + offs_k * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
        w_tile = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        w_tile = _decode_weight(w_tile).to(tl.float32)
        acc += tl.sum(w_tile * x_vec[None, :], axis=1)
    s = tl.load(s_ptr + offs_n * stride_sn, mask=mask_n, other=1.0).to(tl.float32)
    acc = acc * s
    if has_bias:
        acc += tl.load(bias_ptr + offs_n * stride_b, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs_n * stride_on, acc.to(out_ptr.dtype.element_ty), mask=mask_n)


def _rowwise_w8a16_gemm_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    out_ptr,
    m_dim,
    n_dim,
    k_dim,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_sn,
    stride_b,
    stride_om,
    stride_on,
    has_bias: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * block_m + tl.arange(0, block_m)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    mask_m = offs_m < m_dim
    mask_n = offs_n < n_dim
    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    for k_start in range(0, k_dim, block_k):
        offs_k = k_start + tl.arange(0, block_k)
        mask_k = offs_k < k_dim
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        w_tile = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        w_tile = _decode_weight(w_tile).to(x_tile.dtype)
        acc += tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)
    s = tl.load(s_ptr + offs_n * stride_sn, mask=mask_n, other=1.0).to(tl.float32)
    acc = acc * s[None, :]
    if has_bias:
        b = tl.load(bias_ptr + offs_n * stride_b, mask=mask_n, other=0.0).to(tl.float32)
        acc += b[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@functools.cache
def _kernels() -> tuple[Any, Any, Any, Any, Any, Any]:
    from ayaka.utils.import_utils import require_module

    triton = require_module(
        "triton",
        capability="ops.triton",
        remedy="install it on Linux or WSL2 with `uv sync --extra cu130 --extra triton`",
    )
    globals()["tl"] = require_module(
        "triton.language",
        capability="ops.triton",
        remedy="install it on Linux or WSL2 with `uv sync --extra cu130 --extra triton`",
    )
    globals()["_decode_weight"] = triton.jit(_decode_e4m3fn)
    return (
        triton,
        triton.jit(_block_fp8_gemv_kernel),
        triton.jit(_block_fp8_w8a16_gemm_kernel),
        triton.jit(_block_fp8_prefill_fp8dot_kernel),
        triton.jit(_rowwise_w8a16_gemv_kernel),
        triton.jit(_rowwise_w8a16_gemm_kernel),
    )


def can_use_triton_block_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    block: tuple[int, int] | None,
) -> bool:
    """Whether the Triton block-FP8 kernel can run this projection on CUDA ``sm_80``+."""
    if block is None or not has_triton():
        return False
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
        return False
    if weight.dtype != torch.float8_e4m3fn:
        return False
    group_n, group_k = block
    if group_n not in _POWER_OF_TWO_BLOCKS or group_k not in _POWER_OF_TWO_BLOCKS:
        return False
    cc = device_compute_capability(x.device)
    return cc is not None and cc >= (8, 0) and scale.is_cuda


def can_use_triton_w8a16(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    block: tuple[int, int] | None,
) -> bool:
    """Whether the Ampere W8A16 per-row FP8 kernel can run on ``sm_80`` / ``sm_86``."""
    if block is not None or not has_triton():
        return False
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
        return False
    if weight.dtype != torch.float8_e4m3fn:
        return False
    cc = device_compute_capability(x.device)
    return cc is not None and cc >= (8, 0) and scale.is_cuda


def triton_block_fp8_linear(
    flat_x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    flat_out: torch.Tensor,
    *,
    block: tuple[int, int],
) -> None:
    """Run ``flat_x @ (block_scale * weight).T + bias`` with Triton block-FP8 kernels."""
    m_dim, k_dim = int(flat_x.shape[0]), int(flat_x.shape[1])
    n_dim = int(weight.shape[0])
    if m_dim == 0 or n_dim == 0:
        return
    group_n, group_k = block
    if 1 <= m_dim <= 4 and group_n == 128 and group_k == 128 and (k_dim & 127) == 0:
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        if cuda_kernels.fp8_block128_gemv(flat_x, weight, scale, bias, flat_out):
            return
    triton, gemv_kernel, w8a16_kernel, fp8dot_kernel, _, _ = _kernels()
    b_ptr = bias if bias is not None else flat_out
    stride_b = 0 if bias is None else bias.stride(0)
    has_bias = bias is not None
    cc = device_compute_capability(flat_x.device)
    has_fp8_tc = cc is not None and cc >= (8, 9)
    if not has_fp8_tc:
        weight = weight.view(torch.uint8)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*AnnAssign.*", category=DeprecationWarning)
        if m_dim == 1:
            block_n = min(16, group_n)
            grid = (triton.cdiv(n_dim, block_n),)
            gemv_kernel[grid](
                flat_x,
                weight,
                scale,
                b_ptr,
                flat_out,
                n_dim,
                k_dim,
                flat_x.stride(1),
                weight.stride(0),
                weight.stride(1),
                scale.stride(0),
                scale.stride(1),
                stride_b,
                flat_out.stride(1),
                has_bias=has_bias,
                block_n=block_n,
                group_n=group_n,
                group_k=group_k,
                num_warps=4,
            )
            return

        if m_dim <= 16 or not has_fp8_tc or group_n < 64 or group_k < 64:
            block_m = 16 if m_dim <= 16 else 64
            block_n = min(64, group_n)
            block_k = min(64, group_k)
            grid = (triton.cdiv(m_dim, block_m), triton.cdiv(n_dim, block_n))
            w8a16_kernel[grid](
                flat_x,
                weight,
                scale,
                b_ptr,
                flat_out,
                m_dim,
                n_dim,
                k_dim,
                flat_x.stride(0),
                flat_x.stride(1),
                weight.stride(0),
                weight.stride(1),
                scale.stride(0),
                scale.stride(1),
                stride_b,
                flat_out.stride(0),
                flat_out.stride(1),
                has_bias=has_bias,
                block_m=block_m,
                block_n=block_n,
                block_k=block_k,
                group_n=group_n,
                group_k=group_k,
                num_warps=4,
                num_stages=2,
            )
            return

        # sm_89+ prefill (M > 16): native FP8 Tensor Core tl.dot with per-block-K activation scales.
        block_m = 64
        block_n = min(128, group_n)
        block_k = min(128, group_k)
        grid = (triton.cdiv(m_dim, block_m), triton.cdiv(n_dim, block_n))
        fp8dot_kernel[grid](
            flat_x,
            weight,
            scale,
            b_ptr,
            flat_out,
            m_dim,
            n_dim,
            k_dim,
            flat_x.stride(0),
            flat_x.stride(1),
            weight.stride(0),
            weight.stride(1),
            scale.stride(0),
            scale.stride(1),
            stride_b,
            flat_out.stride(0),
            flat_out.stride(1),
            has_bias=has_bias,
            fp8_max=FP8_E4M3_MAX,
            eps=_FP8_MIN_EPS,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            group_n=group_n,
            group_k=group_k,
            num_warps=4,
            num_stages=2,
        )


def triton_w8a16_rowwise_linear(
    flat_x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    flat_out: torch.Tensor,
) -> None:
    """Weight-only W8A16 per-row FP8 GEMM for Ampere GPUs (``sm_80`` / ``sm_86``)."""
    m_dim, k_dim = int(flat_x.shape[0]), int(flat_x.shape[1])
    n_dim = int(weight.shape[0])
    if m_dim == 0 or n_dim == 0:
        return
    triton, _, _, _, gemv_kernel, gemm_kernel = _kernels()
    cc = device_compute_capability(flat_x.device)
    if cc is None or cc < (8, 9):
        weight = weight.view(torch.uint8)
    s_1d = scale.reshape(n_dim)
    b_ptr = bias if bias is not None else flat_out
    stride_b = 0 if bias is None else bias.stride(0)
    has_bias = bias is not None
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*AnnAssign.*", category=DeprecationWarning)
        if m_dim == 1:
            block_n = 16
            block_k = 128
            grid = (triton.cdiv(n_dim, block_n),)
            gemv_kernel[grid](
                flat_x,
                weight,
                s_1d,
                b_ptr,
                flat_out,
                n_dim,
                k_dim,
                flat_x.stride(1),
                weight.stride(0),
                weight.stride(1),
                s_1d.stride(0),
                stride_b,
                flat_out.stride(1),
                has_bias=has_bias,
                block_n=block_n,
                block_k=block_k,
                num_warps=4,
            )
            return
        block_m = 16 if m_dim <= 16 else 64
        block_n = 64
        block_k = 64
        grid = (triton.cdiv(m_dim, block_m), triton.cdiv(n_dim, block_n))
        gemm_kernel[grid](
            flat_x,
            weight,
            s_1d,
            b_ptr,
            flat_out,
            m_dim,
            n_dim,
            k_dim,
            flat_x.stride(0),
            flat_x.stride(1),
            weight.stride(0),
            weight.stride(1),
            s_1d.stride(0),
            stride_b,
            flat_out.stride(0),
            flat_out.stride(1),
            has_bias=has_bias,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            num_warps=4,
            num_stages=2,
        )
