"""Which request runs in each step: requests, step contracts, the waiting queue and the scheduler.

Public names are resolved from the module that defines them on first access, so importing this
package never loads torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.scheduler.backend import (
        NativeSchedulerAdapter,
        SchedulerBackendInfo,
        native_scheduler_available,
        resolve_scheduler_backend,
    )
    from ayaka.scheduler.composer import (
        DEFAULT_TPOT_SLO_MS,
        ComposedStep,
        MixedBudgetComposer,
        StepComposer,
        StepStrategy,
        StrictSplitComposer,
    )
    from ayaka.scheduler.native import NativeScheduler
    from ayaka.scheduler.preemption import (
        DropRecomputePolicy,
        PreemptionPolicy,
        PreemptState,
        SwapHandle,
        SwapToHostPolicy,
    )
    from ayaka.scheduler.queue import RequestQueue, SchedulingPolicy, by_slo_slack
    from ayaka.scheduler.request import Request, RequestEvent, RequestStatus
    from ayaka.scheduler.roofline import (
        ExecutionPath,
        HardwareProfile,
        OnlineRooflineSwitcher,
        RooflineDecision,
        SpilledSegment,
        crossover_batch_size,
    )
    from ayaka.scheduler.scheduler import Scheduler
    from ayaka.scheduler.slo_admission import (
        OnlineLatencyModel,
        PrefillWork,
        TransferRates,
        TransferTier,
    )
    from ayaka.scheduler.step import StepInput, StepOutput

__all__ = [
    "DEFAULT_TPOT_SLO_MS",
    "ComposedStep",
    "DropRecomputePolicy",
    "ExecutionPath",
    "HardwareProfile",
    "MixedBudgetComposer",
    "NativeScheduler",
    "NativeSchedulerAdapter",
    "OnlineLatencyModel",
    "OnlineRooflineSwitcher",
    "PreemptState",
    "PreemptionPolicy",
    "PrefillWork",
    "Request",
    "RequestEvent",
    "RequestQueue",
    "RequestStatus",
    "RooflineDecision",
    "Scheduler",
    "SchedulerBackendInfo",
    "SchedulingPolicy",
    "SpilledSegment",
    "StepComposer",
    "StepInput",
    "StepOutput",
    "StepStrategy",
    "StrictSplitComposer",
    "SwapHandle",
    "SwapToHostPolicy",
    "TransferRates",
    "TransferTier",
    "by_slo_slack",
    "crossover_batch_size",
    "native_scheduler_available",
    "resolve_scheduler_backend",
]

_EXPORTS = {
    "backend": (
        "NativeSchedulerAdapter",
        "SchedulerBackendInfo",
        "native_scheduler_available",
        "resolve_scheduler_backend",
    ),
    "composer": (
        "DEFAULT_TPOT_SLO_MS",
        "ComposedStep",
        "MixedBudgetComposer",
        "StepComposer",
        "StepStrategy",
        "StrictSplitComposer",
    ),
    "native": ("NativeScheduler",),
    "preemption": (
        "DropRecomputePolicy",
        "PreemptState",
        "PreemptionPolicy",
        "SwapHandle",
        "SwapToHostPolicy",
    ),
    "queue": ("RequestQueue", "SchedulingPolicy", "by_slo_slack"),
    "request": ("Request", "RequestEvent", "RequestStatus"),
    "roofline": (
        "ExecutionPath",
        "HardwareProfile",
        "OnlineRooflineSwitcher",
        "RooflineDecision",
        "SpilledSegment",
        "crossover_batch_size",
    ),
    "scheduler": ("Scheduler",),
    "slo_admission": ("OnlineLatencyModel", "PrefillWork", "TransferRates", "TransferTier"),
    "step": ("StepInput", "StepOutput"),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
