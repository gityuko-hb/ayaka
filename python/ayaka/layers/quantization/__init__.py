"""Quantized linear layers: the method contract and its formats.

Public names are resolved from their submodule on first access.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.layers.quantization.fp8 import Fp8Method
    from ayaka.layers.quantization.lut3 import (
        LLOYD_MAX_3BIT_LUT,
        LUT3_BLOCK_ELEMS,
        LUT3_WORDS_PER_BLOCK,
        UNIFORM_SYM_3BIT_LUT,
        Lut3Method,
        pack_lut3_weights,
        quantize_lut3_weights,
        unpack_lut3_weights,
    )
    from ayaka.layers.quantization.method import (
        UNQUANTIZED,
        QuantMethod,
        Unquantized,
        quant_method,
    )
    from ayaka.layers.quantization.rht import RHT_DEFAULT_SEED, block_rht, block_rht_inverse
    from ayaka.layers.quantization.w4a16 import W4A16Method, repack_w4a16_tensors

__all__ = [
    "LLOYD_MAX_3BIT_LUT",
    "LUT3_BLOCK_ELEMS",
    "LUT3_WORDS_PER_BLOCK",
    "RHT_DEFAULT_SEED",
    "UNIFORM_SYM_3BIT_LUT",
    "UNQUANTIZED",
    "Fp8Method",
    "Lut3Method",
    "QuantMethod",
    "Unquantized",
    "W4A16Method",
    "block_rht",
    "block_rht_inverse",
    "pack_lut3_weights",
    "quant_method",
    "quantize_lut3_weights",
    "repack_w4a16_tensors",
    "unpack_lut3_weights",
]

_EXPORTS = {
    "fp8": ("Fp8Method",),
    "lut3": (
        "LLOYD_MAX_3BIT_LUT",
        "LUT3_BLOCK_ELEMS",
        "LUT3_WORDS_PER_BLOCK",
        "UNIFORM_SYM_3BIT_LUT",
        "Lut3Method",
        "pack_lut3_weights",
        "quantize_lut3_weights",
        "unpack_lut3_weights",
    ),
    "method": ("UNQUANTIZED", "QuantMethod", "Unquantized", "quant_method"),
    "rht": ("RHT_DEFAULT_SEED", "block_rht", "block_rht_inverse"),
    "w4a16": ("W4A16Method", "repack_w4a16_tensors"),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
