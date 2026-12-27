# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportMissingParameterType=false, reportInvalidTypeForm=false
# Triton 3.8 kernel DSL has no bundled stubs and requires ``tl.constexpr`` type forms.
"""Triton W4A16 (Marlin / GPTQ coalesced-N) linear kernels for NVIDIA ``sm_80``+ GPUs.

Operates on the canonical coalesced-N int32 layout produced by startup repacking:

* ``qweight``: ``[K // 8, N]`` int32 (8 sequential 4-bit weights along ``K``, contiguous ``N``);
* ``scales``: ``[K // G, N]`` in compute dtype (``bf16`` or ``fp16``);
* ``qzeros``: ``[K // G, N // 8]`` int32 (8 sequential 4-bit zero points along ``N``), or ``None``
  when symmetric (implicit zero point ``8``).

Every kernel uses pre-allocated per-device split-K scratch and zero CPU-GPU synchronization, so
it captures and replays cleanly inside CUDA graphs on ``sm_80``, ``sm_86`` and ``sm_89``+.
"""

from __future__ import annotations

import functools
import warnings
from typing import TYPE_CHECKING, Any, Final

import torch

from ayaka.ops.backends.torch.fp8_gemm import device_compute_capability, has_triton

if TYPE_CHECKING:
    from ayaka.ops.linear import W4Packing

__all__ = [
    "can_use_triton_w4a16",
    "triton_w4a16_linear",
]

_SUPPORTED_GROUPS: Final = frozenset({32, 64, 128, 256})
_SPLIT_K: Final[int] = 4
_SPLIT_K_MAX_N: Final[int] = 6144

# Populated lazily by `_kernels()` so importing this module never imports `triton`.
tl: Any = None

#: Fixed-size per-device float32 split-K scratch ``[SPLIT_K * _SPLIT_K_MAX_N]`` (96 KiB).
#: Allocated once at full capacity so CUDA graphs captured over it never see a reallocation.
_splitk_scratch: dict[torch.device, torch.Tensor] = {}


def _partial_buffer(device: torch.device, split_k: int, n_dim: int) -> torch.Tensor:
    need = split_k * n_dim
    cap = max(need, _SPLIT_K * _SPLIT_K_MAX_N)
    buf = _splitk_scratch.get(device)
    if buf is None or buf.numel() < need:
        buf = torch.empty(cap, dtype=torch.float32, device=device)
        if not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
            _splitk_scratch[device] = buf
    return buf[:need].view(split_k, n_dim)


def _w4a16_gemv_kernel(
    x_ptr,
    qw_ptr,
    s_ptr,
    qz_ptr,
    bias_ptr,
    out_ptr,
    n_dim,
    k_dim,
    stride_xk,
    stride_qwk,
    stride_qwn,
    stride_sg,
    stride_sn,
    stride_zg,
    stride_zn,
    stride_b,
    stride_on,
    has_bias: tl.constexpr,
    symmetric: tl.constexpr,
    zp_offset: tl.constexpr,
    group_size: tl.constexpr,
    block_n: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    mask_n = offs_n < n_dim
    acc = tl.zeros((block_n,), dtype=tl.float32)

    num_groups = k_dim // group_size
    words_per_group: tl.constexpr = group_size // 8
    zp_word_idx = offs_n // 8
    zp_shift = (offs_n % 8) * 4

    for g in range(0, num_groups):
        s = tl.load(s_ptr + g * stride_sg + offs_n * stride_sn, mask=mask_n, other=0.0).to(
            tl.float32
        )
        if symmetric:
            z = tl.full((block_n,), 8.0, dtype=tl.float32)
        else:
            zp_w = tl.load(qz_ptr + g * stride_zg + zp_word_idx * stride_zn, mask=mask_n, other=0)
            z = ((zp_w >> zp_shift) & 0xF).to(tl.float32) + zp_offset

        dot_q = tl.zeros((block_n,), dtype=tl.float32)
        sum_x = tl.zeros((), dtype=tl.float32)
        base_k = g * group_size
        base_w = g * words_per_group
        for wi in tl.static_range(0, words_per_group):
            w_packed = tl.load(
                qw_ptr + (base_w + wi) * stride_qwk + offs_n * stride_qwn,
                mask=mask_n,
                other=0,
            )
            k0 = base_k + wi * 8
            for j in tl.static_range(0, 8):
                xj = tl.load(x_ptr + (k0 + j) * stride_xk).to(tl.float32)
                sum_x += xj
                qj = ((w_packed >> (j * 4)) & 0xF).to(tl.float32)
                dot_q += qj * xj
        acc += s * (dot_q - z * sum_x)

    if has_bias:
        acc += tl.load(bias_ptr + offs_n * stride_b, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs_n * stride_on, acc.to(out_ptr.dtype.element_ty), mask=mask_n)


def _w4a16_gemv_splitk_kernel(
    x_ptr,
    qw_ptr,
    s_ptr,
    qz_ptr,
    partial_ptr,
    n_dim,
    k_dim,
    stride_xk,
    stride_qwk,
    stride_qwn,
    stride_sg,
    stride_sn,
    stride_zg,
    stride_zn,
    split_k: tl.constexpr,
    symmetric: tl.constexpr,
    zp_offset: tl.constexpr,
    group_size: tl.constexpr,
    block_n: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    mask_n = offs_n < n_dim
    acc = tl.zeros((block_n,), dtype=tl.float32)

    num_groups = k_dim // group_size
    words_per_group: tl.constexpr = group_size // 8
    zp_word_idx = offs_n // 8
    zp_shift = (offs_n % 8) * 4

    for g in range(pid_k, num_groups, split_k):
        s = tl.load(s_ptr + g * stride_sg + offs_n * stride_sn, mask=mask_n, other=0.0).to(
            tl.float32
        )
        if symmetric:
            z = tl.full((block_n,), 8.0, dtype=tl.float32)
        else:
            zp_w = tl.load(qz_ptr + g * stride_zg + zp_word_idx * stride_zn, mask=mask_n, other=0)
            z = ((zp_w >> zp_shift) & 0xF).to(tl.float32) + zp_offset

        dot_q = tl.zeros((block_n,), dtype=tl.float32)
        sum_x = tl.zeros((), dtype=tl.float32)
        base_k = g * group_size
        base_w = g * words_per_group
        for wi in tl.static_range(0, words_per_group):
            w_packed = tl.load(
                qw_ptr + (base_w + wi) * stride_qwk + offs_n * stride_qwn,
                mask=mask_n,
                other=0,
            )
            k0 = base_k + wi * 8
            for j in tl.static_range(0, 8):
                xj = tl.load(x_ptr + (k0 + j) * stride_xk).to(tl.float32)
                sum_x += xj
                qj = ((w_packed >> (j * 4)) & 0xF).to(tl.float32)
                dot_q += qj * xj
        acc += s * (dot_q - z * sum_x)

    tl.store(partial_ptr + pid_k * n_dim + offs_n, acc, mask=mask_n)


def _w4a16_reduce_kernel(
    partial_ptr,
    bias_ptr,
    out_ptr,
    n_dim,
    stride_b,
    stride_on,
    split_k: tl.constexpr,
    has_bias: tl.constexpr,
    block_n: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    mask_n = offs_n < n_dim
    acc = tl.zeros((block_n,), dtype=tl.float32)
    for sk in tl.static_range(0, split_k):
        acc += tl.load(partial_ptr + sk * n_dim + offs_n, mask=mask_n, other=0.0)
    if has_bias:
        acc += tl.load(bias_ptr + offs_n * stride_b, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs_n * stride_on, acc.to(out_ptr.dtype.element_ty), mask=mask_n)


def _w4a16_gemm_kernel(
    x_ptr,
    qw_ptr,
    s_ptr,
    qz_ptr,
    bias_ptr,
    out_ptr,
    m_dim,
    n_dim,
    k_dim,
    stride_xm,
    stride_xk,
    stride_qwk,
    stride_qwn,
    stride_sg,
    stride_sn,
    stride_zg,
    stride_zn,
    stride_b,
    stride_om,
    stride_on,
    has_bias: tl.constexpr,
    symmetric: tl.constexpr,
    zp_offset: tl.constexpr,
    group_size: tl.constexpr,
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
    zp_word_idx = offs_n // 8
    zp_shift = (offs_n % 8) * 4

    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    words_k: tl.constexpr = block_k // 8
    offs_wk = tl.arange(0, words_k)
    shifts = tl.arange(0, 8) * 4

    for k_start in range(0, k_dim, block_k):
        offs_k = k_start + tl.arange(0, block_k)
        mask_k = offs_k < k_dim
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        g = k_start // group_size
        s = tl.load(s_ptr + g * stride_sg + offs_n * stride_sn, mask=mask_n, other=0.0).to(
            tl.float32
        )
        if symmetric:
            z = tl.full((block_n,), 8.0, dtype=tl.float32)
        else:
            zp_w = tl.load(qz_ptr + g * stride_zg + zp_word_idx * stride_zn, mask=mask_n, other=0)
            z = ((zp_w >> zp_shift) & 0xF).to(tl.float32) + zp_offset

        # Load each packed int32 once (words_k = block_k // 8 rows), unpack in registers.
        mask_wk = (k_start // 8 + offs_wk) < (k_dim // 8)
        wp = tl.load(
            qw_ptr + (k_start // 8 + offs_wk[:, None]) * stride_qwk + offs_n[None, :] * stride_qwn,
            mask=mask_wk[:, None] & mask_n[None, :],
            other=0,
        )
        w_q = (
            ((wp[:, None, :] >> shifts[None, :, None]) & 0xF)
            .reshape(block_k, block_n)
            .to(tl.float32)
        )
        w_deq = ((w_q - z[None, :]) * s[None, :]).to(x_tile.dtype)
        acc += tl.dot(x_tile, w_deq, out_dtype=tl.float32)

    if has_bias:
        b = tl.load(bias_ptr + offs_n * stride_b, mask=mask_n, other=0.0).to(tl.float32)
        acc += b[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@functools.cache
def _kernels() -> tuple[Any, Any, Any, Any, Any]:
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
    return (
        triton,
        triton.jit(_w4a16_gemv_kernel),
        triton.jit(_w4a16_gemv_splitk_kernel),
        triton.jit(_w4a16_reduce_kernel),
        triton.jit(_w4a16_gemm_kernel),
    )


def can_use_triton_w4a16(
    x: torch.Tensor,
    qweight: torch.Tensor,
    *,
    group_size: int,
    packing: W4Packing,
) -> bool:
    """Whether the fast Triton W4A16 kernel can execute this projection on ``sm_80``+."""
    if not has_triton():
        return False
    if packing not in ("marlin", "gptq"):
        return False
    if group_size not in _SUPPORTED_GROUPS:
        return False
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
        return False
    if qweight.dtype != torch.int32:
        return False
    cc = device_compute_capability(x.device)
    return cc is not None and cc >= (8, 0)


def triton_w4a16_linear(
    flat_x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    bias: torch.Tensor | None,
    flat_out: torch.Tensor,
    *,
    group_size: int,
    symmetric: bool,
    zp_offset: int,
) -> None:
    """Run ``flat_x @ dequant(qweight, scales, qzeros).T + bias`` on ``sm_80``+ with Triton."""
    m_dim, k_dim = int(flat_x.shape[0]), int(flat_x.shape[1])
    n_dim = int(qweight.shape[1])
    if m_dim == 0 or n_dim == 0:
        return
    if 1 <= m_dim <= 4:
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        if cuda_kernels.int4_gemv(
            flat_x,
            qweight,
            scales,
            qzeros,
            bias,
            flat_out,
            group_size=group_size,
            packing="marlin",
            symmetric=symmetric,
            zp_offset=zp_offset,
        ):
            return
    triton, gemv_kernel, splitk_kernel, reduce_kernel, gemm_kernel = _kernels()
    is_sym = symmetric or qzeros is None
    qz_ptr = qweight if is_sym else qzeros
    stride_zg = 0 if is_sym or qzeros is None else qzeros.stride(0)
    stride_zn = 0 if is_sym or qzeros is None else qzeros.stride(1)
    b_ptr = bias if bias is not None else flat_out
    stride_b = 0 if bias is None else bias.stride(0)
    has_bias = bias is not None

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*AnnAssign.*", category=DeprecationWarning)
        if m_dim == 1:
            num_groups = k_dim // group_size
            # Use split-K when N is small relative to K (e.g. down_proj: K=12288, N=4096).
            if n_dim <= _SPLIT_K_MAX_N and num_groups >= _SPLIT_K * 4:
                block_n = 128
                partial = _partial_buffer(flat_x.device, _SPLIT_K, n_dim)
                grid_sk = (triton.cdiv(n_dim, block_n), _SPLIT_K)
                splitk_kernel[grid_sk](
                    flat_x,
                    qweight,
                    scales,
                    qz_ptr,
                    partial,
                    n_dim,
                    k_dim,
                    flat_x.stride(1),
                    qweight.stride(0),
                    qweight.stride(1),
                    scales.stride(0),
                    scales.stride(1),
                    stride_zg,
                    stride_zn,
                    split_k=_SPLIT_K,
                    symmetric=is_sym,
                    zp_offset=zp_offset,
                    group_size=group_size,
                    block_n=block_n,
                    num_warps=4,
                )
                grid_red = (triton.cdiv(n_dim, 256),)
                reduce_kernel[grid_red](
                    partial,
                    b_ptr,
                    flat_out,
                    n_dim,
                    stride_b,
                    flat_out.stride(1),
                    split_k=_SPLIT_K,
                    has_bias=has_bias,
                    block_n=256,
                    num_warps=4,
                )
                return

            block_n = 128
            grid = (triton.cdiv(n_dim, block_n),)
            gemv_kernel[grid](
                flat_x,
                qweight,
                scales,
                qz_ptr,
                b_ptr,
                flat_out,
                n_dim,
                k_dim,
                flat_x.stride(1),
                qweight.stride(0),
                qweight.stride(1),
                scales.stride(0),
                scales.stride(1),
                stride_zg,
                stride_zn,
                stride_b,
                flat_out.stride(1),
                has_bias=has_bias,
                symmetric=is_sym,
                zp_offset=zp_offset,
                group_size=group_size,
                block_n=block_n,
                num_warps=4,
            )
            return

        block_m = 16 if m_dim <= 16 else 64
        block_n = 64 if m_dim <= 16 else 128
        block_k = min(64, group_size)
        grid = (triton.cdiv(m_dim, block_m), triton.cdiv(n_dim, block_n))
        gemm_kernel[grid](
            flat_x,
            qweight,
            scales,
            qz_ptr,
            b_ptr,
            flat_out,
            m_dim,
            n_dim,
            k_dim,
            flat_x.stride(0),
            flat_x.stride(1),
            qweight.stride(0),
            qweight.stride(1),
            scales.stride(0),
            scales.stride(1),
            stride_zg,
            stride_zn,
            stride_b,
            flat_out.stride(0),
            flat_out.stride(1),
            has_bias=has_bias,
            symmetric=is_sym,
            zp_offset=zp_offset,
            group_size=group_size,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            num_warps=4,
            num_stages=2,
        )
