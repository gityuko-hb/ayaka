"""NVFP4 (E2M1 with FP8-E4M3FN block-16 scales and FP32 tensor global_scale) helpers."""

from __future__ import annotations

from typing import Final

import torch

from ayaka.weights.mxfp4 import FP4_E2M1_LUT, mxfp4_lut

__all__ = [
    "NVFP4_E2M1_MAX",
    "dequantize_nvfp4",
    "nvfp4_kernel_supported",
    "nvfp4_linear",
    "quantize_nvfp4",
]

#: Largest representable magnitude of FP4 E2M1.
NVFP4_E2M1_MAX: Final[float] = 6.0
#: Largest finite magnitude of FP8 E4M3FN block scale.
_FP8_E4M3_MAX: Final[float] = 448.0


def nvfp4_kernel_supported(device: torch.device) -> bool:
    """Whether Ayaka's native CUDA NVFP4 GEMV/GEMM kernel runs on ``device`` (SM80+)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability(device) < (8, 0):
        return False
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    return cuda_kernels.is_available()


def dequantize_nvfp4(
    blocks: torch.Tensor,
    scales: torch.Tensor,
    *,
    global_scale: float = 1.0,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack uint8 NVFP4 ``blocks`` ``[..., G, 8]`` (or ``[..., K//2]``) and FP8-E4M3FN ``scales``.

    ``scales`` may have dtype ``torch.uint8`` (raw E4M3FN bytes) or ``torch.float8_e4m3fn`` with
    shape ``[..., G]`` where ``G = K // 16``.
    """
    if blocks.dtype != torch.uint8:
        raise ValueError(f"nvfp4 blocks must have uint8 dtype, got {blocks.dtype}")
    if scales.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError(f"nvfp4 scales must be uint8 or float8_e4m3fn, got {scales.dtype}")
    if scales.device != blocks.device:
        raise ValueError("nvfp4 blocks and scales must live on the same device")

    if blocks.ndim == scales.ndim and blocks.shape[:-1] == scales.shape[:-1]:
        groups = int(scales.shape[-1])
        if blocks.shape[-1] != groups * 8:
            raise ValueError(
                f"nvfp4 flat blocks width {blocks.shape[-1]} != 8 * groups ({groups * 8})"
            )
        blocks_3d = blocks.reshape(*scales.shape, 8)
    elif (
        blocks.ndim == scales.ndim + 1
        and blocks.shape[:-1] == scales.shape
        and blocks.size(-1) == 8
    ):
        blocks_3d = blocks
    else:
        raise ValueError(
            f"incompatible nvfp4 shapes: blocks={tuple(blocks.shape)}, scales={tuple(scales.shape)}"
        )

    lut = mxfp4_lut(blocks.device, torch.float32)
    *prefix, groups, bytes_per_group = blocks_3d.shape
    rows_total = scales.numel()
    flat_blocks = blocks_3d.reshape(rows_total, bytes_per_group)
    fp8_scales = scales.view(torch.float8_e4m3fn) if scales.dtype == torch.uint8 else scales
    flat_scales = fp8_scales.to(torch.float32).reshape(rows_total, 1)
    # NaN in E4M3FN maps to 0.0f consistently with the native CUDA & CPU kernels.
    flat_scales = torch.nan_to_num(flat_scales, nan=0.0)

    out = torch.empty(rows_total, bytes_per_group * 2, dtype=torch.float32, device=blocks.device)
    out[:, 0::2] = lut[(flat_blocks & 0x0F).to(torch.int64)]
    out[:, 1::2] = lut[(flat_blocks >> 4).to(torch.int64)]
    out.mul_(flat_scales)
    if global_scale != 1.0:
        out.mul_(float(global_scale))
    return out.reshape(*prefix, groups * 16).to(dtype)


def quantize_nvfp4(
    weight: torch.Tensor,
    *,
    global_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Quantize ``weight`` ``[..., K]`` (``K % 16 == 0``) to NVFP4 ``(blocks, scales_u8, gscale)``.

    Returns packed uint8 ``blocks`` ``[..., K // 2]``, uint8 FP8-E4M3FN ``scales``
    ``[..., K // 16]``, and FP32 ``global_scale`` so ``dequantize_nvfp4`` approximates ``weight``.
    """
    if weight.ndim < 1 or weight.size(-1) % 16 != 0:
        raise ValueError(f"nvfp4 requires last dim divisible by 16, got {tuple(weight.shape)}")
    *prefix, k = weight.shape
    groups = k // 16
    w_f32 = weight.detach().to(torch.float32)
    if global_scale is None:
        amax = float(w_f32.abs().max().item()) if w_f32.numel() else 0.0
        gscale = max(amax / (NVFP4_E2M1_MAX * _FP8_E4M3_MAX), 1e-6)
    else:
        gscale = float(global_scale)

    grouped = w_f32.reshape(*prefix, groups, 16)
    blk_max = grouped.abs().amax(dim=-1, keepdim=True)
    raw_scale = (blk_max / (NVFP4_E2M1_MAX * gscale)).clamp(max=_FP8_E4M3_MAX)
    fp8_scale = raw_scale.to(torch.float8_e4m3fn)
    eff_scale = fp8_scale.to(torch.float32) * gscale
    norm = torch.where(eff_scale > 0, grouped / eff_scale, torch.zeros_like(grouped))

    lut = torch.tensor(FP4_E2M1_LUT, dtype=torch.float32, device=weight.device)
    # Find nearest E2M1 code for each value.
    codes = (norm.unsqueeze(-1) - lut).abs().argmin(dim=-1).to(torch.uint8)
    lo = codes[..., 0::2]
    hi = codes[..., 1::2]
    packed = (lo | (hi << 4)).reshape(*prefix, k // 2).contiguous()
    scales_u8 = fp8_scale.view(torch.uint8).squeeze(-1).contiguous()
    return packed, scales_u8, gscale


def nvfp4_linear(
    x: torch.Tensor,
    blocks: torch.Tensor,
    scales: torch.Tensor,
    *,
    global_scale: float = 1.0,
    bias: torch.Tensor | None = None,
    native: bool = True,
) -> torch.Tensor:
    """Run ``x @ dequantize_nvfp4(blocks, scales, global_scale).T + bias``."""
    if blocks.ndim == 3 and blocks.size(-1) == 8:
        blocks_2d = blocks.reshape(blocks.size(0), -1)
    elif blocks.ndim == 2:
        blocks_2d = blocks
    else:
        raise ValueError(f"expected 2D [N, K//2] or 3D [N, K//16, 8] blocks, got {blocks.shape}")
    scales_u8 = scales.view(torch.uint8) if scales.dtype == torch.float8_e4m3fn else scales
    n_dim = int(blocks_2d.size(0))
    k_dim = int(blocks_2d.size(1)) * 2
    if x.size(-1) != k_dim:
        raise ValueError(f"nvfp4_linear input width {x.size(-1)} != weight K {k_dim}")
    if native and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        flat = x.reshape(-1, k_dim).contiguous()
        out = x.new_empty((flat.size(0), n_dim))
        if cuda_kernels.nvfp4_gemm(
            flat,
            blocks_2d.contiguous(),
            scales_u8.contiguous(),
            float(global_scale),
            bias,
            out,
        ):
            return out.reshape(*x.shape[:-1], n_dim)
    dense = dequantize_nvfp4(blocks_2d, scales_u8, global_scale=1.0, dtype=x.dtype)
    if global_scale == 1.0:
        return torch.nn.functional.linear(x, dense, bias)
    out = torch.nn.functional.linear(x, dense).to(torch.float32) * float(global_scale)
    if bias is not None:
        out = out + bias.to(torch.float32)
    return out.to(x.dtype)
