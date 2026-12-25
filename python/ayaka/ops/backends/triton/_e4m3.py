# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportMissingParameterType=false
# Triton 3.8 kernel DSL has no bundled stubs.
"""FP8 E4M3 weights in Triton kernels on every GPU from compute capability 8.0 on.

Triton refuses an E4M3FN pointer below ``sm_89``. There a kernel reads the bytes of the weight
(:func:`e4m3_weight`) and turns them into FP16 itself (:func:`e4m3_decoder`), exactly for all 256
encodings. A kernel written with both runs the native loads on newer GPUs.
"""

from __future__ import annotations

from functools import cache
from importlib import import_module
from typing import TYPE_CHECKING, Any

import torch

from ayaka.ops.backends.torch.fp8_gemm import device_compute_capability

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["e4m3_decoder", "e4m3_weight"]

# Set by `e4m3_decoder()`, so importing this module never imports `triton`.
tl: Any = None


def _decode_e4m3fn(values):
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


@cache
def e4m3_decoder() -> Callable[..., Any]:
    """The Triton function that turns loaded weights into floats; any other type passes through."""
    global tl
    triton = import_module("triton")
    tl = import_module("triton.language")
    return triton.jit(_decode_e4m3fn)


def e4m3_weight(weight: torch.Tensor) -> torch.Tensor:
    """``weight``, or a view of its bytes if it is E4M3FN on a GPU older than ``sm_89``."""
    if weight.dtype != torch.float8_e4m3fn:
        return weight
    capability = device_compute_capability(weight.device)
    if capability is not None and capability >= (8, 9):
        return weight
    return weight.view(torch.uint8)
