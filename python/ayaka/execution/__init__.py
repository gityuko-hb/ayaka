"""One model step: building its inputs, running it, and replaying decode steps as CUDA graphs.

Public names are resolved from the module that defines them on first access. The modules import
torch, so importing this package does not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.execution.async_overlap import (
        DoubleBufferedStaging,
        PackedMetadataSlab,
        PendingSampledTokens,
        PendingStep,
        RingStaging,
        chain_sampled_tokens,
    )
    from ayaka.execution.graph import CapturedBucket, GraphRunner
    from ayaka.execution.inputs import InputBuilder
    from ayaka.execution.layer_grouped_prefill import (
        LayerGroup,
        LayerGroupedPrefillPlan,
        plan_layer_grouped_prefill,
        run_layer_grouped_prefill,
    )
    from ayaka.execution.piecewise_graph import (
        PiecewiseBucketStats,
        PiecewiseGraphRunner,
        PiecewiseSegment,
    )
    from ayaka.execution.runner import ModelRunner
    from ayaka.execution.staged import ModelInputs, StagedDecode, StagedVerify
    from ayaka.execution.state_commit import StateCommitGraph

__all__ = [
    "CapturedBucket",
    "DoubleBufferedStaging",
    "GraphRunner",
    "InputBuilder",
    "LayerGroup",
    "LayerGroupedPrefillPlan",
    "ModelInputs",
    "ModelRunner",
    "PackedMetadataSlab",
    "PendingSampledTokens",
    "PendingStep",
    "PiecewiseBucketStats",
    "PiecewiseGraphRunner",
    "PiecewiseSegment",
    "RingStaging",
    "StagedDecode",
    "StagedVerify",
    "StateCommitGraph",
    "chain_sampled_tokens",
    "plan_layer_grouped_prefill",
    "run_layer_grouped_prefill",
]

_EXPORTS = {
    "async_overlap": (
        "DoubleBufferedStaging",
        "PackedMetadataSlab",
        "PendingSampledTokens",
        "PendingStep",
        "RingStaging",
        "chain_sampled_tokens",
    ),
    "graph": ("CapturedBucket", "GraphRunner"),
    "inputs": ("InputBuilder",),
    "layer_grouped_prefill": (
        "LayerGroup",
        "LayerGroupedPrefillPlan",
        "plan_layer_grouped_prefill",
        "run_layer_grouped_prefill",
    ),
    "piecewise_graph": ("PiecewiseBucketStats", "PiecewiseGraphRunner", "PiecewiseSegment"),
    "runner": ("ModelRunner",),
    "staged": ("ModelInputs", "StagedDecode", "StagedVerify"),
    "state_commit": ("StateCommitGraph",),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
