"""Fused native CUDA normalisation ops implementing :class:`ayaka.ops.norm.NormOps`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.ops.backends.cuda import kernels as cuda_kernels
from ayaka.ops.backends.torch import norm as _torch_norm
from ayaka.ops.backends.torch._checks import require_compute_dtype, require_like

if TYPE_CHECKING:
    import torch

__all__ = ["fused_add_rms_norm", "layer_norm", "rms_norm"]


def rms_norm(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, *, eps: float) -> None:
    op = "cuda.norm.rms_norm"
    require_compute_dtype(op, "x", x)
    require_like(op, "weight", weight, x.shape[-1:], x.dtype)
    require_like(op, "out", out, x.shape, x.dtype)
    if x.is_cuda and cuda_kernels.fused_rms_norm(x, weight, out, eps=eps):
        return
    _torch_norm.rms_norm(x, weight, out, eps=eps)


def layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    *,
    eps: float,
) -> None:
    _torch_norm.layer_norm(x, weight, bias, out, eps=eps)


def fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, *, eps: float
) -> None:
    op = "cuda.norm.fused_add_rms_norm"
    require_compute_dtype(op, "x", x)
    require_like(op, "weight", weight, x.shape[-1:], x.dtype)
    require_like(op, "residual", residual, x.shape, x.dtype)
    if x.is_cuda and cuda_kernels.fused_add_rms_norm(x, residual, weight, eps=eps):
        return
    _torch_norm.fused_add_rms_norm(x, residual, weight, eps=eps)
