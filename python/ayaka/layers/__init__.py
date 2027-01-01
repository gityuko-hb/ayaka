"""Inference-only building blocks of a model: every computation goes through ``ayaka.ops``.

A layer is a :class:`torch.nn.Module` that holds its parameters, is built with
the :class:`~ayaka.ops.backend.OpsBackend` it will call, and allocates its
output on every call. Parameters are created uninitialised and without
gradients; ``ayaka.model_loader`` fills them. No layer touches the KV cache
or a block manager: attention receives its cache through the forward context.

Public names are resolved from their submodule on first access, and a
submodule imports torch, so importing this package does not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.layers.activation import GELU, GELUAndMul, SiLUAndMul
    from ayaka.layers.attention.dense import Attention
    from ayaka.layers.attention.linear import GatedDeltaNetAttention, KimiDeltaAttention
    from ayaka.layers.attention.mla import MultiHeadLatentAttention
    from ayaka.layers.context import (
        FeatureSink,
        ForwardContext,
        RotaryRows,
        StateCheckpointCapture,
    )
    from ayaka.layers.dca import (
        DcaDomainKind,
        DcaDomainSlice,
        dca_attention_reference,
        dca_chunk_len,
        dca_domain_slices,
        dca_group_chunk_id,
        dca_key_positions,
        dca_query_positions,
    )
    from ayaka.layers.embedding.token import LMHead, TokenEmbedding
    from ayaka.layers.ffn.dense import MLP, GatedMLP, SplitGatedMLP
    from ayaka.layers.ffn.moe import MoEBlock, StackedExperts
    from ayaka.layers.linear import Linear
    from ayaka.layers.norm import LayerNorm, RMSNorm, RMSNormGated, ScalelessRMSNorm
    from ayaka.layers.parallel import (
        ColumnParallelLinear,
        ExpertParallelRouter,
        RowParallelLinear,
        ShardedGQAHeadPartition,
        partition_gqa_heads,
    )
    from ayaka.layers.rope import RotaryEmbedding, rope_inverse_frequencies

__all__ = [
    "GELU",
    "MLP",
    "Attention",
    "ColumnParallelLinear",
    "DcaDomainKind",
    "DcaDomainSlice",
    "ExpertParallelRouter",
    "FeatureSink",
    "ForwardContext",
    "GELUAndMul",
    "GatedDeltaNetAttention",
    "GatedMLP",
    "KimiDeltaAttention",
    "LMHead",
    "LayerNorm",
    "Linear",
    "MoEBlock",
    "MultiHeadLatentAttention",
    "RMSNorm",
    "RMSNormGated",
    "RotaryEmbedding",
    "RotaryRows",
    "RowParallelLinear",
    "ScalelessRMSNorm",
    "ShardedGQAHeadPartition",
    "SiLUAndMul",
    "SplitGatedMLP",
    "StackedExperts",
    "StateCheckpointCapture",
    "TokenEmbedding",
    "dca_attention_reference",
    "dca_chunk_len",
    "dca_domain_slices",
    "dca_group_chunk_id",
    "dca_key_positions",
    "dca_query_positions",
    "partition_gqa_heads",
    "rope_inverse_frequencies",
]

_EXPORTS = {
    "activation": ("GELU", "GELUAndMul", "SiLUAndMul"),
    "attention.dense": ("Attention",),
    "attention.linear": ("GatedDeltaNetAttention", "KimiDeltaAttention"),
    "attention.mla": ("MultiHeadLatentAttention",),
    "context": ("FeatureSink", "ForwardContext", "RotaryRows", "StateCheckpointCapture"),
    "dca": (
        "DcaDomainKind",
        "DcaDomainSlice",
        "dca_attention_reference",
        "dca_chunk_len",
        "dca_domain_slices",
        "dca_group_chunk_id",
        "dca_key_positions",
        "dca_query_positions",
    ),
    "embedding.token": ("LMHead", "TokenEmbedding"),
    "ffn.dense": ("MLP", "GatedMLP", "SplitGatedMLP"),
    "ffn.moe": ("MoEBlock", "StackedExperts"),
    "linear": ("Linear",),
    "norm": ("LayerNorm", "RMSNorm", "RMSNormGated", "ScalelessRMSNorm"),
    "parallel": (
        "ColumnParallelLinear",
        "ExpertParallelRouter",
        "RowParallelLinear",
        "ShardedGQAHeadPartition",
        "partition_gqa_heads",
    ),
    "rope": ("RotaryEmbedding", "rope_inverse_frequencies"),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
