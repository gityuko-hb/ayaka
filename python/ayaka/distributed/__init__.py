"""Optional Multi-GPU distributed runtime (L6): TP, PP, EP, and Symmetric IPC AllReduce.

Lazily exported via :func:`~ayaka.utils.lazy_exports.build_lazy_exports`; never imported
by ``ayaka.__init__`` or the single-device path. Implements L2 ``CollectiveOps``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.distributed.allreduce import SymmetricAllReduce
    from ayaka.distributed.groups import (
        EmulatedFabric,
        EmulatedProcessGroup,
        ParallelTopology,
        RankCoords,
        TorchProcessGroup,
    )
    from ayaka.distributed.pipeline import PipelineScheduleResult, PipelineStage, run_1f1b_pipeline
    from ayaka.distributed.ring_attention import RingAttention, RingLayout

__all__ = [
    "EmulatedFabric",
    "EmulatedProcessGroup",
    "ParallelTopology",
    "PipelineScheduleResult",
    "PipelineStage",
    "RankCoords",
    "RingAttention",
    "RingLayout",
    "SymmetricAllReduce",
    "TorchProcessGroup",
    "run_1f1b_pipeline",
]

_EXPORTS = {
    "allreduce": ("SymmetricAllReduce",),
    "groups": (
        "EmulatedFabric",
        "EmulatedProcessGroup",
        "ParallelTopology",
        "RankCoords",
        "TorchProcessGroup",
    ),
    "pipeline": ("PipelineScheduleResult", "PipelineStage", "run_1f1b_pipeline"),
    "ring_attention": ("RingAttention", "RingLayout"),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
