"""Where a device's memory goes: the budget ledger, the plan that fills it, the step workspace.

``plan_budget`` is a pure function of integers, so planning needs no device and no
torch; ``MemoryBudget`` is the ledger the engine reserves the result in;
``Workspace`` is the scratch buffer a step takes temporary memory from. Public
names are resolved from their submodule on first access.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.memory.budget import (
        BUDGET_OWNERS,
        BudgetInputs,
        BudgetOwner,
        BudgetPlan,
        DraftCost,
        ExpertCost,
        KVCost,
        MemoryBudget,
        plan_budget,
    )
    from ayaka.memory.expert_format import (
        ExpertSlabLayout,
        ExpertWeightFormat,
        compute_expert_slab_layout,
        expert_weight_format_from_dtype,
        expert_weight_format_from_quant,
    )
    from ayaka.memory.expert_pool import ExpertPool, PagedExpertPool, PagedExpertStats
    from ayaka.memory.host_policy import HostMemoryPlan, plan_host_memory
    from ayaka.memory.host_probe import PinningProbeResult, probe_host_pinning
    from ayaka.memory.pinned_ring import (
        DEFAULT_PIN_SEGMENT_BYTES,
        FreeSpanSet,
        PinnedAllocation,
        ZeroBouncePinnedRing,
    )
    from ayaka.memory.placement import (
        SLICE_ALIGNMENT,
        PlacementLimits,
        StagingPlan,
        WeightAccess,
        WeightPlacement,
        WeightRole,
        WeightSlice,
        WeightTier,
        WeightUnit,
        plan_placement,
    )
    from ayaka.memory.workspace import WORKSPACE_ALIGNMENT, Workspace

__all__ = [
    "BUDGET_OWNERS",
    "DEFAULT_PIN_SEGMENT_BYTES",
    "SLICE_ALIGNMENT",
    "WORKSPACE_ALIGNMENT",
    "BudgetInputs",
    "BudgetOwner",
    "BudgetPlan",
    "DraftCost",
    "ExpertCost",
    "ExpertPool",
    "ExpertSlabLayout",
    "ExpertWeightFormat",
    "FreeSpanSet",
    "HostMemoryPlan",
    "KVCost",
    "MemoryBudget",
    "PagedExpertPool",
    "PagedExpertStats",
    "PinnedAllocation",
    "PinningProbeResult",
    "PlacementLimits",
    "StagingPlan",
    "WeightAccess",
    "WeightPlacement",
    "WeightRole",
    "WeightSlice",
    "WeightTier",
    "WeightUnit",
    "Workspace",
    "ZeroBouncePinnedRing",
    "compute_expert_slab_layout",
    "expert_weight_format_from_dtype",
    "expert_weight_format_from_quant",
    "plan_budget",
    "plan_host_memory",
    "plan_placement",
    "probe_host_pinning",
]

_EXPORTS = {
    "budget": (
        "BUDGET_OWNERS",
        "BudgetInputs",
        "BudgetOwner",
        "BudgetPlan",
        "DraftCost",
        "ExpertCost",
        "KVCost",
        "MemoryBudget",
        "plan_budget",
    ),
    "expert_format": (
        "ExpertSlabLayout",
        "ExpertWeightFormat",
        "compute_expert_slab_layout",
        "expert_weight_format_from_dtype",
        "expert_weight_format_from_quant",
    ),
    "expert_pool": ("ExpertPool", "PagedExpertPool", "PagedExpertStats"),
    "host_policy": ("HostMemoryPlan", "plan_host_memory"),
    "host_probe": ("PinningProbeResult", "probe_host_pinning"),
    "pinned_ring": (
        "DEFAULT_PIN_SEGMENT_BYTES",
        "FreeSpanSet",
        "PinnedAllocation",
        "ZeroBouncePinnedRing",
    ),
    "placement": (
        "SLICE_ALIGNMENT",
        "PlacementLimits",
        "StagingPlan",
        "WeightAccess",
        "WeightPlacement",
        "WeightRole",
        "WeightSlice",
        "WeightTier",
        "WeightUnit",
        "plan_placement",
    ),
    "workspace": ("WORKSPACE_ALIGNMENT", "Workspace"),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
