"""Triton linear ops backend; implements :class:`ayaka.ops.linear.LinearOps`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.ops.backends.torch import linear as torch_linear

if TYPE_CHECKING:
    import torch

    from ayaka.ops.linear import W4Packing

__all__ = ["linear", "lut3_linear", "scaled_linear", "w4a16_linear"]


def linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor
) -> None:
    """Dense compute-dtype linear projection (delegates to cuBLAS via torch)."""
    torch_linear.linear(x, weight, bias, out)


def scaled_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    *,
    block: tuple[int, int] | None,
    input_scale: torch.Tensor | None = None,
) -> None:
    """Quantized FP8 linear projection using Triton block-FP8 / ``_scaled_mm`` / W8A16."""
    torch_linear.scaled_linear(x, weight, scale, bias, out, block=block, input_scale=input_scale)


def w4a16_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    *,
    group_size: int = 128,
    packing: W4Packing = "awq",
    symmetric: bool = False,
    zp_offset: int = 0,
) -> None:
    """Quantized W4A16 linear projection using Triton W4A16 kernels when available."""
    torch_linear.w4a16_linear(
        x,
        qweight,
        scales,
        qzeros,
        bias,
        out,
        group_size=group_size,
        packing=packing,
        symmetric=symmetric,
        zp_offset=zp_offset,
    )


def lut3_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    lut: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    *,
    group_size: int = 128,
) -> None:
    """3-bit LUT-3 weight-only linear projection (delegates to native CUDA / torch)."""
    torch_linear.lut3_linear(x, qweight, scales, lut, bias, out, group_size=group_size)
