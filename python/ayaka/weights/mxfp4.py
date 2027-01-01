"""MXFP4 (E2M1 with UE8M0 block-32 scales) weight unpacking and dequantization."""

from __future__ import annotations

import os
from typing import Final

import torch

__all__ = [
    "FP4_E2M1_LUT",
    "dequantize_mxfp4",
    "mxfp4_linear",
    "mxfp4_lut",
    "nvfp4_supported",
    "quantize_mxfp4",
    "rounds_activations",
]

#: Ordered 4-bit E2M1 value lookup table matching OpenAI gpt-oss / Hugging Face MXFP4 encoding.
FP4_E2M1_LUT: Final[tuple[float, ...]] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

_E2M1_EXPONENT_BIAS: Final = 127
#: Rows up to which activations are never rounded: a decode or verify step.
_W4A4_ROWS: Final = 64
_LUT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def mxfp4_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return the cached 16-entry FP4 LUT tensor on ``device`` without H2D copies inside graphs."""
    key = (device, dtype)
    cached = _LUT_CACHE.get(key)
    if cached is None:
        with torch.inference_mode(False):
            cached = torch.tensor(FP4_E2M1_LUT, dtype=dtype, device=device)
        _LUT_CACHE[key] = cached
    return cached


def dequantize_mxfp4(
    blocks: torch.Tensor,
    scales: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack uint8 MXFP4 ``blocks`` ``[..., G, 16]`` and UE8M0 ``scales`` ``[..., G]``.

    Returns dense floating weights ``[..., G * 32]`` in ``dtype`` matching
    :func:`transformers.integrations.mxfp4.convert_moe_packed_tensors` element values.
    """
    if blocks.dtype != torch.uint8:
        raise ValueError(f"mxfp4 blocks must have uint8 dtype, got {blocks.dtype}")
    if scales.dtype != torch.uint8:
        raise ValueError(f"mxfp4 scales must have uint8 dtype, got {scales.dtype}")
    if blocks.shape[:-1] != scales.shape:
        raise ValueError(
            f"mxfp4 blocks leading shape {tuple(blocks.shape[:-1])} must match scales "
            f"{tuple(scales.shape)}"
        )

    if blocks.ndim < 2 or blocks.size(-1) != 16 or scales.device != blocks.device:
        raise ValueError("expected MXFP4 blocks of 16 bytes with colocated scales")
    lut = mxfp4_lut(blocks.device, dtype)
    *prefix, groups, bytes_per_group = blocks.shape
    rows_total = scales.numel()
    flat_blocks = blocks.reshape(rows_total, bytes_per_group)
    flat_scales = (scales.to(torch.int32) - _E2M1_EXPONENT_BIAS).reshape(rows_total, 1)

    out = torch.empty(rows_total, bytes_per_group * 2, dtype=dtype, device=blocks.device)
    out[:, 0::2] = lut[(flat_blocks & 0x0F).to(torch.int64)]
    out[:, 1::2] = lut[(flat_blocks >> 4).to(torch.int64)]
    torch.ldexp(out, flat_scales, out=out)
    return out.reshape(*prefix, groups * bytes_per_group * 2)


def quantize_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round ``[..., G * 32]`` values to MXFP4: ``(blocks [..., G, 16], scales [..., G])``.

    Every 32 values share the smallest power of two with which the largest of them is at most 7, so
    that no value is further from its code than half a step. A value halfway between two codes
    takes the larger one.
    """
    if x.ndim < 1 or x.size(-1) % 32:
        raise ValueError(f"expected a multiple of 32 values in a row, got shape {tuple(x.shape)}")
    groups = x.float().reshape(*x.shape[:-1], x.size(-1) // 32, 32)
    most = groups.abs().amax(-1, keepdim=True)
    exponent = torch.frexp(most).exponent - 3  # most / 2^exponent is in [4, 8)
    exponent = exponent + (torch.ldexp(most, -exponent) > 7.0).to(exponent.dtype)
    exponent = torch.where(most > 0, exponent, 0).clamp(-126, 127)
    scaled = torch.ldexp(groups, -exponent)
    steps = torch.tensor((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), device=x.device)
    codes = torch.bucketize(scaled.abs().contiguous(), steps, right=True)
    codes = (codes + 8 * (scaled < 0)).to(torch.uint8)
    blocks = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return blocks, (exponent.squeeze(-1) + _E2M1_EXPONENT_BIAS).to(torch.uint8)


def rounds_activations(device: torch.device) -> bool:
    """Whether long products round their activations to MXFP4 too, for speed.

    That loses accuracy, so it has to be asked for with ``AYAKA_FP4_W4A4_PREFILL=1``, and it is
    done only on GPUs with an instruction for it (compute capability 12.x).
    """
    return (
        os.environ.get("AYAKA_FP4_W4A4_PREFILL") == "1"
        and device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device)[0] == 12
    )


def nvfp4_supported(device: torch.device) -> bool:
    """Architecture gate only. NVFP4 requires a separate E4M3 block-16 kernel."""
    return (
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device)[0] >= 10
    )


def mxfp4_linear(
    x: torch.Tensor,
    blocks: torch.Tensor,
    scales: torch.Tensor,
    *,
    native: bool = False,
    allow_w4a4: bool = False,
) -> torch.Tensor:
    """Fused W4A16 (or opt-in W4A4 when ``allow_w4a4=True`` on long prefill steps)."""
    if (
        blocks.ndim < 3
        or blocks.shape[-1] != 16
        or scales.shape != blocks.shape[:-1]
        or x.ndim < 1
        or x.size(-1) != 32 * blocks.size(-2)
        or x.device != blocks.device
        or x.device != scales.device
        or blocks.dtype != torch.uint8
        or scales.dtype != torch.uint8
    ):
        raise ValueError("invalid MXFP4 projection shape or dtype")
    if blocks.ndim > 3:
        if blocks.shape[:-3] != x.shape[:-1]:
            raise ValueError("routed MXFP4 projection batch mismatch")
        if not x.numel():
            return x.new_empty((*x.shape[:-1], blocks.size(-3)))
        # The number of routed rows is a graph bucket constant.
        rows = x.reshape(-1, x.size(-1))
        weights = blocks.reshape(-1, *blocks.shape[-3:])
        exponents = scales.reshape(-1, *scales.shape[-2:])
        if native and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            from ayaka.ops.backends.cuda.kernels import mxfp4_routed_linear

            out = x.new_empty((rows.size(0), blocks.size(-3)))
            if mxfp4_routed_linear(
                rows.contiguous(), weights.contiguous(), exponents.contiguous(), out
            ):
                return out.reshape(*x.shape[:-1], blocks.size(-3))
        rows_1 = rows.unsqueeze(1)
        return torch.cat(
            [
                mxfp4_linear(rows_1[i], weights[i], exponents[i], native=native)
                for i in range(rows.size(0))
            ]
        ).reshape(*x.shape[:-1], blocks.size(-3))
    if native and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        from ayaka.ops.backends.cuda.kernels import mxfp4_gemm, mxfp4_w4a4_gemm

        flat = x.reshape(-1, x.size(-1)).contiguous()
        out = x.new_empty((flat.size(0), blocks.size(0)))
        if (
            allow_w4a4
            and flat.size(0) > _W4A4_ROWS
            and rounds_activations(x.device)
            and mxfp4_w4a4_gemm(flat, blocks.contiguous(), scales.contiguous(), out)
        ):
            return out.reshape(*x.shape[:-1], blocks.size(0))
        if mxfp4_gemm(flat, blocks.contiguous(), scales.contiguous(), out):
            return out.reshape(*x.shape[:-1], blocks.size(0))
    return torch.nn.functional.linear(x, dequantize_mxfp4(blocks, scales, dtype=x.dtype))
