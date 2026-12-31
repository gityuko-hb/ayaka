"""Dense FP32 projections with one reduction order for prefill, decode and verify."""

from __future__ import annotations

import torch

from ayaka.ops.backends.cuda import kernels
from ayaka.ops.backends.torch import linear as reference

__all__ = ["CudaLinearOps"]

# Fixed cuBLAS shape for older libraries and unsupported weight layouts.
_ROWS = 8


class CudaLinearOps:
    """Keep cuBLAS from switching dot-product reductions with the request batch."""

    scaled_linear = staticmethod(reference.scaled_linear)
    w4a16_linear = staticmethod(reference.w4a16_linear)
    lut3_linear = staticmethod(reference.lut3_linear)

    @staticmethod
    def linear(
        x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor
    ) -> None:
        if kernels.linear_f32(x, weight, bias, out):
            return
        if (
            not x.is_cuda
            or x.dtype != torch.float32
            or x.ndim != 2
            or not x.numel()
            or weight.ndim != 2
            or weight.shape[1] != x.shape[1]
            or out.shape != (x.shape[0], weight.shape[0])
            or (bias is not None and bias.shape != (weight.shape[0],))
            or any(t.device != x.device or t.dtype != x.dtype for t in (weight, out))
            or (bias is not None and (bias.device != x.device or bias.dtype != x.dtype))
        ):
            reference.linear(x, weight, bias, out)
            return

        # A single row would normally use GEMV. Give every row, including
        # the last partial tile, exactly the same GEMM shape and strides.
        w = weight.t()
        for start in range(0, x.shape[0], _ROWS):
            tile = x[start : start + _ROWS].contiguous()
            rows = tile.shape[0]
            if rows < _ROWS:
                tile = torch.nn.functional.pad(tile, (0, 0, 0, _ROWS - rows))
            out[start : start + rows].copy_(torch.mm(tile, w)[:rows])
        if bias is not None:
            out.add_(bias)
