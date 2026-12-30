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
        SealKVStepView,
        SparseIndexBuffers,
    )
    from ayaka.ops.linear import LinearOps
    from ayaka.ops.linear_attention import (
        LinearAttentionMetadata,
        LinearAttentionOps,
        LinearVerifyStepView,
        RecurrentStateBuffers,
    )
    from ayaka.ops.mla import MLAOps
    from ayaka.ops.moe import MoeOps
    from ayaka.ops.norm import NormOps
    from ayaka.ops.relative_attention import RelativeAttentionOps, WindowSpan
    from ayaka.ops.rope import RopeOps
    from ayaka.ops.sampling import DrawStream, SamplingOps
    from ayaka.ops.sealkv_tiered import (
        PartialAttentionState,
        SealKVTieredOps,
        empty_partial,
        finalize_partial,
        merge_partials_fp32,
        partial_from_scores,
    )

__all__ = [
    "FP8_E4M3_CODEC",
    "GRAPH_FAMILIES",
    "RAW_CODEC",
    "SUPPORTED_KV_CODECS",
    "ActivationOps",
    "AttentionMetadata",
    "AttentionOps",
    "BackendCaps",
    "BackendFamilies",
    "CollectiveOps",
    "DrawStream",
    "EmbeddingOps",
    "FamilyName",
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
    "PartialAttentionState",
    "RecurrentStateBuffers",
    "RelativeAttentionOps",
    "RopeOps",
    "SamplingOps",
    "SealKVStepView",
    "SealKVTieredOps",
    "SingleDeviceCollectives",
    "SparseIndexBuffers",
    "WindowSpan",
    "available_backends",
    "empty_partial",
    "finalize_partial",
    "load_backend",
    "merge_partials_fp32",
    "partial_from_scores",
    "register_backend",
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
        "SealKVStepView",
        "SparseIndexBuffers",
    ),
    "linear": ("LinearOps",),
    "linear_attention": (
        "LinearAttentionMetadata",
        "LinearAttentionOps",
        "LinearVerifyStepView",
        "RecurrentStateBuffers",
    ),
    "mla": ("MLAOps",),
    "moe": ("MoeOps",),
    "norm": ("NormOps",),
    "relative_attention": ("RelativeAttentionOps", "WindowSpan"),
    "rope": ("RopeOps",),
    "sampling": ("DrawStream", "SamplingOps"),
    "sealkv_tiered": (
        "PartialAttentionState",
        "SealKVTieredOps",
        "empty_partial",
        "finalize_partial",
        "merge_partials_fp32",
        "partial_from_scores",
    ),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
