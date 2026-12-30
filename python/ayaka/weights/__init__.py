"""What tensors look like on disk: descriptions, file formats and name mapping.

``weights`` knows checkpoints, not models. A model declares the parameters it
needs as :class:`TensorSpec` and a :class:`WeightMapping`; a checkpoint is read
into a :class:`WeightManifest` from file headers alone; matching the two before
any tensor is read is :meth:`WeightMapping.bind`. Reading the bytes and
building a model from them is ``ayaka.model_loader``'s job.

Public names are resolved from their submodule on first access.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.weights.aypk import (
        AYPK_ALIGNMENT,
        AYPK_LAYOUT_EXPERT_SLAB,
        AYPK_LAYOUT_LUT3,
        AYPK_LAYOUT_MARLIN_W4,
        AYPK_LAYOUT_PACKED_INT4,
        AYPK_LAYOUT_RHT_LUT3,
        AYPK_LAYOUT_ROW_MAJOR,
        AYPK_LAYOUT_STACKED_3D,
        AYPK_MAGIC,
        AYPK_VERSION,
        EXPERT_SLAB_SUFFIX,
        AypkFile,
        AypkTensorEntry,
        compute_source_fingerprint,
        packed_cache_directory,
        write_aypk,
    )
    from ayaka.weights.gguf import GGMLType, GGUFFile, GGUFTensor, gguf_hf_config, read_gguf
    from ayaka.weights.manifest import WeightManifest
    from ayaka.weights.mapping import WeightMapping
    from ayaka.weights.modelopt import (
        MXFP8,
        NVFP4,
        check_mxfp8_scales,
        check_nvfp4_scales,
        dequantize_modelopt_nvfp4,
        dequantize_mxfp8,
        precision_from_config,
        precision_from_names,
    )
    from ayaka.weights.mxfp4 import FP4_E2M1_LUT, dequantize_mxfp4, mxfp4_lut
    from ayaka.weights.nvfp4 import (
        NVFP4_E2M1_MAX,
        dequantize_nvfp4,
        nvfp4_kernel_supported,
        nvfp4_linear,
        quantize_nvfp4,
    )
    from ayaka.weights.quant import (
        QuantFormat,
        QuantProducer,
        ScaleLayout,
        qwen3_5_target13_quant_plan,
        read_quant_format,
    )
    from ayaka.weights.quant_plan import ModuleQuantRule, QuantPlan
    from ayaka.weights.safetensors import SafetensorsFile
    from ayaka.weights.spec import TensorSpec
    from ayaka.weights.tensor import TensorRef

__all__ = [
    "AYPK_ALIGNMENT",
    "AYPK_LAYOUT_EXPERT_SLAB",
    "AYPK_LAYOUT_LUT3",
    "AYPK_LAYOUT_MARLIN_W4",
    "AYPK_LAYOUT_PACKED_INT4",
    "AYPK_LAYOUT_RHT_LUT3",
    "AYPK_LAYOUT_ROW_MAJOR",
    "AYPK_LAYOUT_STACKED_3D",
    "AYPK_MAGIC",
    "AYPK_VERSION",
    "EXPERT_SLAB_SUFFIX",
    "FP4_E2M1_LUT",
    "MXFP8",
    "NVFP4",
    "NVFP4_E2M1_MAX",
    "AypkFile",
    "AypkTensorEntry",
    "GGMLType",
    "GGUFFile",
    "GGUFTensor",
    "ModuleQuantRule",
    "QuantFormat",
    "QuantPlan",
    "QuantProducer",
    "SafetensorsFile",
    "ScaleLayout",
    "TensorRef",
    "TensorSpec",
    "WeightManifest",
    "WeightMapping",
    "check_mxfp8_scales",
    "check_nvfp4_scales",
    "compute_source_fingerprint",
    "dequantize_modelopt_nvfp4",
    "dequantize_mxfp4",
    "dequantize_mxfp8",
    "dequantize_nvfp4",
    "gguf_hf_config",
    "mxfp4_lut",
    "nvfp4_kernel_supported",
    "nvfp4_linear",
    "packed_cache_directory",
    "precision_from_config",
    "precision_from_names",
    "quantize_nvfp4",
    "qwen3_5_target13_quant_plan",
    "read_gguf",
    "read_quant_format",
    "write_aypk",
]

_EXPORTS = {
    "aypk": (
        "AYPK_ALIGNMENT",
        "AYPK_LAYOUT_EXPERT_SLAB",
        "AYPK_LAYOUT_LUT3",
        "AYPK_LAYOUT_MARLIN_W4",
        "AYPK_LAYOUT_PACKED_INT4",
        "AYPK_LAYOUT_RHT_LUT3",
        "AYPK_LAYOUT_ROW_MAJOR",
        "AYPK_LAYOUT_STACKED_3D",
        "AYPK_MAGIC",
        "AYPK_VERSION",
        "EXPERT_SLAB_SUFFIX",
        "AypkFile",
        "AypkTensorEntry",
        "compute_source_fingerprint",
        "packed_cache_directory",
        "write_aypk",
    ),
    "gguf": ("GGMLType", "GGUFFile", "GGUFTensor", "gguf_hf_config", "read_gguf"),
    "manifest": ("WeightManifest",),
    "mapping": ("WeightMapping",),
    "modelopt": (
        "MXFP8",
        "NVFP4",
        "check_mxfp8_scales",
        "check_nvfp4_scales",
        "dequantize_modelopt_nvfp4",
        "dequantize_mxfp8",
        "precision_from_config",
        "precision_from_names",
    ),
    "mxfp4": ("FP4_E2M1_LUT", "dequantize_mxfp4", "mxfp4_lut"),
    "nvfp4": (
        "NVFP4_E2M1_MAX",
        "dequantize_nvfp4",
        "nvfp4_kernel_supported",
        "nvfp4_linear",
        "quantize_nvfp4",
    ),
    "quant_plan": ("ModuleQuantRule", "QuantPlan"),
    "quant": (
        "QuantFormat",
        "QuantProducer",
        "ScaleLayout",
        "qwen3_5_target13_quant_plan",
        "read_quant_format",
    ),
    "safetensors": ("SafetensorsFile",),
    "spec": ("TensorSpec",),
    "tensor": ("TensorRef",),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
