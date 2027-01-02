"""The waiting queue and the policies that order it.

A policy is a pure function from a request to a sort key; smaller keys are served first and equal
keys are served in the order the requests joined. :class:`RequestQueue` owns the structure and knows
no policy by name, so a new order is one more function.
"""

from __future__ import annotations

import heapq
from typing import TYPE_CHECKING, Protocol

from ayaka.core.errors import EngineError
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ayaka.configs.scheduler import SchedulingPolicyName
    from ayaka.core.types import RequestId
    from ayaka.scheduler.request import Request

__all__ = [
    "RequestQueue",
    "SchedulingPolicy",
    "by_priority",
    "by_slo_slack",
    "fcfs",
    "resolve_policy",
]

#: Prefill cost assumed for a request queued before the engine measured its own speed.
_DEFAULT_PREFILL_US_PER_TOKEN = 100


class SchedulingPolicy(Protocol):
    """Maps a request to its place in the queue: smaller keys go first, ties by arrival order."""

    def __call__(self, request: Request, /) -> tuple[int, ...]:
        """Return the sort key of ``request``; it must not change while the request waits."""
        ...


def fcfs(request: Request, /) -> tuple[int, ...]:
    """First come, first served: every request has the same key, so arrival order decides."""
    del request
    return ()


def by_priority(request: Request, /) -> tuple[int, ...]:
    """Higher ``priority`` first; requests of one priority go first come, first served."""
    return (-request.priority,)


def by_slo_slack(request: Request, /) -> tuple[int, ...]:
    """Order by priority lane, then by the latest moment the prefill can start and still be on time.

    That moment is the request's first-token target or its deadline, whichever is earlier, minus
    the prefill time estimated when it was queued. ``now`` is the same for every request compared
    at one instant, so leaving it out keeps the order and lets the heap key stay fixed while a
    request waits. Requests with neither a target nor a deadline follow the others inside the
    same priority lane.
    """
    lane = -request.priority
    due = min((t for t in (request.ttft_target, request.deadline) if t is not None), default=None)
    if due is None:
        return (lane, 1, 0)
    estimated_prefill_us = (
        request.prompt_length * _DEFAULT_PREFILL_US_PER_TOKEN
        if request.prefill_seconds is None
        else int(request.prefill_seconds * 1_000_000)
    )
    return (lane, 0, int(due * 1_000_000) - estimated_prefill_us)


# ``cache_aware`` keeps the queue in arrival order; the scheduler picks near its head by the
# prefix cache, which changes while requests wait, so it cannot be a sort key.
_POLICIES: dict[str, SchedulingPolicy] = {
    "fcfs": fcfs,
    "priority": by_priority,
    "cache_aware": fcfs,
    "slo_slack": by_slo_slack,
}


def resolve_policy(name: SchedulingPolicyName) -> SchedulingPolicy:
    """The policy a :data:`~ayaka.configs.scheduler.SchedulingPolicyName` stands for.

    Raises:
        KeyError: If the name is unknown; ``SchedulerConfig`` has already refused such a name.
    """
    return _POLICIES[name]


class RequestQueue:
    """Waiting requests in service order.

    Pushing and popping cost ``O(log n)``; removing a request is lazy and costs ``O(1)`` until the
    next ``peek`` or ``pop`` reaches its stale entry.

    Args:
        policy: How requests are ordered; first come, first served by default.
    """

    def __init__(
        self,
        policy: SchedulingPolicy = fcfs,
        *,
        max_bypasses: int | None = None,
    ) -> None:
        self._policy = policy
        self._max_bypasses = (
            require_int(max_bypasses, "max_bypasses", minimum=1)
            if max_bypasses is not None
            else None
        )
        self._heap: list[tuple[tuple[int, ...], int, RequestId]] = []
        self._live: dict[RequestId, tuple[tuple[int, ...], int, Request]] = {}
        self._arrival_seq: dict[RequestId, int] = {}
        self._bypass_counts: dict[RequestId, int] = {}
        self._counter = 0

    def __len__(self) -> int:
        return len(self._live)

    def __contains__(self, request_id: object) -> bool:
        return request_id in self._live

    def __iter__(self) -> Iterator[Request]:
        """The waiting requests in the order they would be served."""
        for _key, _seq, request in sorted(self._live.values(), key=lambda entry: entry[:2]):
            yield request

    def bypass_count(self, request_id: RequestId) -> int:
        """How many later-arriving requests were served ahead of ``request_id``."""
        return self._bypass_counts.get(request_id, 0)

    def push(self, request: Request) -> None:
        """Add a request behind the ones that rank no worse.

        Raises:
            EngineError: If a request with the same id is already queued.
        """
        if request.request_id in self._live:
            raise EngineError(f"request {request.request_id!r} is already queued")
        key = self._policy(request)
        self._counter += 1
        self._live[request.request_id] = (key, self._counter, request)
        if self._max_bypasses is not None:
            self._arrival_seq[request.request_id] = self._counter
            self._bypass_counts[request.request_id] = 0
        heapq.heappush(self._heap, (key, self._counter, request.request_id))

    def peek(self) -> Request | None:
        """The request that would be served next, or ``None`` when the queue is empty."""
        self._drop_stale()
        if not self._heap:
            return None
        return self._live[self._heap[0][2]][2]

    def first(self, count: int) -> list[Request]:
        """Up to ``count`` waiting requests, in the order they would be served."""
        if count < 1:
            return []
        self._drop_stale()
        wanted = count
        while True:
            entries = heapq.nsmallest(wanted, self._heap)
            live = [
                self._live[request_id][2]
                for _key, seq, request_id in entries
                if (entry := self._live.get(request_id)) is not None and entry[1] == seq
            ]
            if len(live) >= count or len(entries) == len(self._heap):
                return live[:count]
            wanted *= 2

    def pop(self) -> Request:
        """Remove and return the request that is served next.

        Raises:
            IndexError: If the queue is empty.
        """
        self._drop_stale()
        if not self._heap:
            raise IndexError("pop from an empty RequestQueue")
        _key, _seq, request_id = heapq.heappop(self._heap)
        request = self._live.pop(request_id)[2]
        if self._max_bypasses is not None:
            popped_arrival = self._arrival_seq.pop(request_id, 0)
            self._bypass_counts.pop(request_id, None)
            self._record_bypasses(popped_priority=request.priority, popped_arrival=popped_arrival)
        return request

    def remove(self, request_id: RequestId) -> Request:
        """Take a request out of the queue wherever it is.

        Raises:
            KeyError: If the request is not queued.
        """
        request = self._live.pop(request_id)[2]
        if self._max_bypasses is not None:
            self._arrival_seq.pop(request_id, None)
            self._bypass_counts.pop(request_id, None)
        return request

    def _record_bypasses(self, *, popped_priority: int, popped_arrival: int) -> None:
        """Age older requests in the same priority lane and promote starved ones to lane head."""
        limit = self._max_bypasses
        if limit is None:
            return
        for rid, (key, _seq, req) in list(self._live.items()):
            if req.priority != popped_priority:
                continue
            arr = self._arrival_seq.get(rid, 0)
            if arr < popped_arrival:
                count = self._bypass_counts.get(rid, 0) + 1
                self._bypass_counts[rid] = count
                if count >= limit and not (len(key) >= 2 and key[1] == -1):
                    promoted_key = (-req.priority, -1, arr)
                    self._counter += 1
                    self._live[rid] = (promoted_key, self._counter, req)
                    heapq.heappush(self._heap, (promoted_key, self._counter, rid))

    def _drop_stale(self) -> None:
        while self._heap:
            _key, seq, request_id = self._heap[0]
            entry = self._live.get(request_id)
            if entry is not None and entry[1] == seq:
                return
            heapq.heappop(self._heap)
