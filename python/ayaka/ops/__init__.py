"""The kernel boundary: op contracts owned by Ayaka, implemented by backends.

Importing this package does not import torch; a backend's library is imported
when ``load_backend`` selects it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.ops.activation import (
        ActivationOps,
    )
    from ayaka.ops.attention import (
        AttentionMetadata,
        AttentionOps,
    )
    from ayaka.ops.backend import (
        available_backends,
        BackendCaps,
        BackendFamilies,
        FamilyName,
        GRAPH_FAMILIES,
        load_backend,
        OpsBackend,
        register_backend,
    )
    from ayaka.ops.collectives import (
        CollectiveOps,
        SingleDeviceCollectives,
    )
    from ayaka.ops.embedding import (
        EmbeddingOps,
    )
    from ayaka.ops.kvcache import (
        FP8_E4M3_CODEC,
        KVBuffers,
        KVCacheOps,
        LatentKVBuffers,
        RAW_CODEC,
        SealKVStepView,
        SparseIndexBuffers,
        SUPPORTED_KV_CODECS,
    )
    from ayaka.ops.linear import (
        FP8_GEMM_MIN_SM,
        Fp8KernelRoute,
        LinearOps,
        select_fp8_route,
        select_w4a16_route,
        W4A16_MIN_SM,
        W4A16KernelRoute,
        W4Packing,
    )
    from ayaka.ops.linear_attention import (
        LinearAttentionMetadata,
        LinearAttentionOps,
        LinearVerifyStepView,
        RecurrentStateBuffers,
    )
    from ayaka.ops.mla import (
        MLAOps,
    )
    from ayaka.ops.moe import (
        MoeOps,
    )
    from ayaka.ops.norm import (
        NormOps,
    )
    from ayaka.ops.rope import (
        RopeOps,
    )
    from ayaka.ops.sampling import (
        DrawStream,
        SamplingOps,
    )

__all__ = [
    "ActivationOps",
    "AttentionMetadata",
    "AttentionOps",
    "BackendCaps",
    "BackendFamilies",
    "CollectiveOps",
    "DrawStream",
    "EmbeddingOps",
    "FP8_E4M3_CODEC",
    "FP8_GEMM_MIN_SM",
    "FamilyName",
    "Fp8KernelRoute",
    "GRAPH_FAMILIES",
    "KVBuffers",
    "KVCacheOps",
    "LatentKVBuffers",
    "LinearAttentionMetadata",
    "LinearAttentionOps",
    "LinearOps",
    "LinearVerifyStepView",
    "MLAOps",
    "MoeOps",
    "NormOps",
    "OpsBackend",
    "RAW_CODEC",
    "RecurrentStateBuffers",
    "RopeOps",
    "SUPPORTED_KV_CODECS",
    "SamplingOps",
    "SealKVStepView",
    "SingleDeviceCollectives",
    "SparseIndexBuffers",
    "W4A16KernelRoute",
    "W4A16_MIN_SM",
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
        "SparseIndexBuffers",
        "SealKVStepView",
    ),
    "linear": (
        "LinearOps",
        "FP8_GEMM_MIN_SM",
        "W4A16_MIN_SM",
        "Fp8KernelRoute",
        "W4A16KernelRoute",
        "W4Packing",
        "select_fp8_route",
        "select_w4a16_route",
    ),
    "linear_attention": (
        "LinearAttentionMetadata",
        "LinearAttentionOps",
        "RecurrentStateBuffers",
        "LinearVerifyStepView",
    ),
    "mla": ("MLAOps",),
    "moe": ("MoeOps",),
    "norm": ("NormOps",),
    "rope": ("RopeOps",),
    "sampling": ("DrawStream", "SamplingOps"),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
