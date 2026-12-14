"""Victim selection and timeout helpers for scheduler preemption."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.core.errors import PreemptedTimeoutError

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ayaka.configs.scheduler import PreemptionPolicyName
    from ayaka.core.errors import ErrorInfo
    from ayaka.scheduler.request import Request

__all__ = ["preempted_timeout_error", "select_victim"]


def select_victim(running: Iterable[Request], policy: PreemptionPolicyName) -> Request:
    """Choose which running request to preempt under KV pressure.

    ``"newest"`` picks the lowest-priority request, breaking ties by latest
    arrival (most recently admitted). ``"lowest_progress"`` picks the lowest
    priority, then fewest emitted tokens, then fewest computed tokens, then
    latest arrival.

    Raises:
        ValueError: If ``running`` is empty.
    """
    victim: Request | None = None
    if policy == "lowest_progress":
        best_progress: tuple[int, int, int, float] | None = None
        for req in running:
            key = (-req.priority, -len(req.output), -req.computed, req.arrival)
            if best_progress is None or key >= best_progress:
                best_progress = key
                victim = req
    else:
        best_newest: tuple[int, float] | None = None
        for req in running:
            key_newest = (-req.priority, req.arrival)
            if best_newest is None or key_newest >= best_newest:
                best_newest = key_newest
                victim = req
    if victim is None:
        raise ValueError("cannot select a preemption victim from an empty running set")
    return victim


def preempted_timeout_error(request: Request, elapsed: float) -> ErrorInfo:
    """Structured error when a preempted request exceeds ``preemption_timeout``."""
    return PreemptedTimeoutError(
        f"request {request.request_id!r} remained preempted for {elapsed:.2f}s"
    ).to_info()
