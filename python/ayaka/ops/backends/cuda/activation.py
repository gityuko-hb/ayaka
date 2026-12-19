"""Fused native CUDA activation ops implementing :class:`ayaka.ops.activation.ActivationOps`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.core.errors import BackendError
from ayaka.ops.backends.cuda import kernels as cuda_kernels
from ayaka.ops.backends.torch import activation as _torch_activation
from ayaka.ops.backends.torch._checks import require_compute_dtype, require_like

if TYPE_CHECKING:
    import torch

__all__ = ["gelu", "gelu_and_mul", "silu_and_mul"]


def gelu(x: torch.Tensor, out: torch.Tensor, *, tanh: bool) -> None:
    _torch_activation.gelu(x, out, tanh=tanh)


def silu_and_mul(x: torch.Tensor, out: torch.Tensor) -> None:
    op = "cuda.activation.silu_and_mul"
    require_compute_dtype(op, "x", x)
    width, odd = divmod(x.shape[-1], 2)
    if odd:
        raise BackendError(
            f"{op}: x packs two halves along its last dimension, which is {x.shape[-1]}",
            context={"op": op, "argument": "x"},
        )
    require_like(op, "out", out, (*x.shape[:-1], width), x.dtype)
    if x.is_cuda and cuda_kernels.fused_silu_and_mul(x, out):
        return
    _torch_activation.silu_and_mul(x, out)


def gelu_and_mul(x: torch.Tensor, out: torch.Tensor, *, tanh: bool) -> None:
    _torch_activation.gelu_and_mul(x, out, tanh=tanh)
