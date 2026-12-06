"""The kernel boundary: op contracts owned by Ayaka, implemented by backends.

Importing this package does not import torch; a backend's library is imported
when ``load_backend`` selects it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.ops.activation import ActivationOps
    from ayaka.ops.attention import AttentionMetadata, AttentionOps
    from ayaka.ops.backend import (
        GRAPH_FAMILIES,
        BackendCaps,
        BackendFamilies,
        FamilyName,
        OpsBackend,
        available_backends,
        load_backend,
        register_backend,
    )
    from ayaka.ops.collectives import CollectiveOps, SingleDeviceCollectives
    from ayaka.ops.embedding import EmbeddingOps
    from ayaka.ops.kvcache import (
        FP8_E4M3_CODEC,
        RAW_CODEC,
        SUPPORTED_KV_CODECS,
        KVBuffers,
        KVCacheOps,
        LatentKVBuffers,
    )
    from ayaka.ops.linear import (
        FP8_GEMM_MIN_SM,
        W4A16_MIN_SM,
        Fp8KernelRoute,
        LinearOps,
        W4A16KernelRoute,
        W4Packing,
        select_fp8_route,
        select_w4a16_route,
    )
    from ayaka.ops.linear_attention import (
        LinearAttentionMetadata,
        LinearAttentionOps,
        RecurrentStateBuffers,
    )
    from ayaka.ops.mla import MLAOps
    from ayaka.ops.moe import MoeOps
    from ayaka.ops.norm import NormOps
    from ayaka.ops.rope import RopeOps
    from ayaka.ops.sampling import DrawStream, SamplingOps

__all__ = [
    "FP8_E4M3_CODEC",
    "FP8_GEMM_MIN_SM",
    "GRAPH_FAMILIES",
    "RAW_CODEC",
    "SUPPORTED_KV_CODECS",
    "W4A16_MIN_SM",
    "ActivationOps",
    "AttentionMetadata",
    "AttentionOps",
    "BackendCaps",
    "BackendFamilies",
    "CollectiveOps",
    "DrawStream",
    "EmbeddingOps",
    "FamilyName",
    "Fp8KernelRoute",
    "KVBuffers",
    "KVCacheOps",
    "LatentKVBuffers",
    "LinearAttentionMetadata",
    "LinearAttentionOps",
    "LinearOps",
    "MLAOps",
    "MoeOps",
    "NormOps",
    "OpsBackend",
    "RecurrentStateBuffers",
    "RopeOps",
    "SamplingOps",
    "SingleDeviceCollectives",
    "W4A16KernelRoute",
    "W4Packing",
    "available_backends",
    "load_backend",
    "register_backend",
    "select_fp8_route",
    "select_w4a16_route",
]

_EXPORTS = {
    "activation": ("ActivationOps",),
    "attention": ("AttentionMetadata", "AttentionOps"),
    "backend": (
        "GRAPH_FAMILIES",
        "BackendCaps",
        "BackendFamilies",
        "FamilyName",
        "OpsBackend",
        "available_backends",
        "load_backend",
        "register_backend",
    ),
    "collectives": ("CollectiveOps", "SingleDeviceCollectives"),
    "embedding": ("EmbeddingOps",),
    "kvcache": (
        "FP8_E4M3_CODEC",
        "RAW_CODEC",
        "SUPPORTED_KV_CODECS",
        "KVBuffers",
        "KVCacheOps",
        "LatentKVBuffers",
    ),
    "linear": (
        "FP8_GEMM_MIN_SM",
        "W4A16_MIN_SM",
        "Fp8KernelRoute",
        "LinearOps",
        "W4A16KernelRoute",
        "W4Packing",
        "select_fp8_route",
        "select_w4a16_route",
    ),
    "linear_attention": (
        "LinearAttentionMetadata",
        "LinearAttentionOps",
        "RecurrentStateBuffers",
    ),
    "mla": ("MLAOps",),
    "moe": ("MoeOps",),
    "norm": ("NormOps",),
    "rope": ("RopeOps",),
    "sampling": ("DrawStream", "SamplingOps"),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
