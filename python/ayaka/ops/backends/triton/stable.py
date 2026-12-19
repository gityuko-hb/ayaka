# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportInvalidTypeForm=false, reportUnknownParameterType=false, reportMissingParameterType=false
# Triton DSL specializes pointers and tl.constexpr arguments at compile time.
"""Dense projections with the same reduction order for every row count.

This opt-in backend isolates batch-size effects in greedy parity diagnostics.
Quantized layers and unsupported layouts retain the reference implementation.
"""

from __future__ import annotations

from functools import cache
from importlib import import_module
from typing import Any

import torch

from ayaka.ops.backends.torch import linear as reference

__all__ = ["StableLinear"]

tl: Any = None


def _projection(x, weight, out, rows, width: tl.constexpr, columns: tl.constexpr):
    m = tl.program_id(0) * 16 + tl.arange(0, 16)
    n = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, 64)
    acc = tl.zeros((16, 64), tl.float32)
    for start in range(0, width, 64):
        a = tl.load(x + m[:, None] * width + start + k[None, :], m[:, None] < rows, 0.0)
        b = tl.load(weight + n[:, None] * width + start + k[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(out + m[:, None] * columns + n[None, :], acc, m[:, None] < rows)


@cache
def _kernel() -> Any:
    global tl
    tl = import_module("triton.language")
    return import_module("triton").jit(_projection)


class StableLinear:
    """Use a fixed 16-row tile and FP32 accumulation along the full input dimension."""

    scaled_linear = staticmethod(reference.scaled_linear)
    w4a16_linear = staticmethod(reference.w4a16_linear)
    lut3_linear = staticmethod(reference.lut3_linear)

    @staticmethod
    def linear(
        x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor
    ) -> None:
        if (
            not x.is_cuda
            or not x.numel()
            or x.dtype not in (torch.float16, torch.bfloat16)
            or bias is not None
            or weight.ndim != 2
            or x.ndim < 2
            or not weight.numel()
            or x.shape[-1] != weight.shape[1]
            or out.shape != (*x.shape[:-1], weight.shape[0])
            or weight.shape[0] % 64
            or weight.shape[1] % 64
            or any(
                t.device != x.device
                or t.dtype != x.dtype
                or not t.is_contiguous()
                or t.numel() >= 2**31
                for t in (x, weight, out)
            )
        ):
            reference.linear(x, weight, bias, out)
            return
        columns, width = weight.shape
        rows = x.numel() // width
        with torch.cuda.device(x.device):
            _kernel()[((rows + 15) // 16, columns // 64)](
                x, weight, out, rows, width, columns, num_warps=2
            )
