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
    from ayaka.scheduler.preemption import (
        DropRecomputePolicy,
        PreemptionPolicy,
        PreemptState,
        SwapHandle,
        SwapToHostPolicy,
    )
    from ayaka.scheduler.queue import RequestQueue, SchedulingPolicy, by_slo_slack
    from ayaka.scheduler.request import Request, RequestEvent, RequestStatus
    from ayaka.scheduler.scheduler import Scheduler
    from ayaka.scheduler.step import StepInput, StepOutput

__all__ = [
    "DropRecomputePolicy",
    "NativeSchedulerAdapter",
    "PreemptState",
    "PreemptionPolicy",
    "Request",
    "RequestEvent",
    "RequestQueue",
    "RequestStatus",
    "Scheduler",
    "SchedulerBackendInfo",
    "SchedulingPolicy",
    "StepInput",
    "StepOutput",
    "SwapHandle",
    "SwapToHostPolicy",
    "by_slo_slack",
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
    "preemption": (
        "DropRecomputePolicy",
        "PreemptState",
        "PreemptionPolicy",
        "SwapHandle",
        "SwapToHostPolicy",
    ),
    "queue": ("RequestQueue", "SchedulingPolicy", "by_slo_slack"),
    "request": ("Request", "RequestEvent", "RequestStatus"),
    "scheduler": ("Scheduler",),
    "step": ("StepInput", "StepOutput"),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
