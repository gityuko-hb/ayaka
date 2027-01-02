"""The roster of a scheduler: every request that has not finished, and the one way each ends.

:class:`Roster` owns the live, running and awaiting-release sets and the pending events; every end
of a request goes through :meth:`Roster.finish`: it sets the reason, frees the KV, releases the
batch row and queues the last event. :class:`InFlight` is what the scheduler remembers about the
step it handed out, to check the answer against. Both are the scheduler's own state, not a public
contract.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ayaka.core.errors import CapacityError, RequestTimeout
from ayaka.core.types import FinishReason, ForwardMode
from ayaka.scheduler.preemption import preempted_timeout_error, select_victim
from ayaka.scheduler.request import Request, RequestEvent, RequestStatus
from ayaka.scheduler.slo_admission import PrefillWork

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

    from ayaka.core.errors import ErrorInfo
    from ayaka.core.outputs import TokenLogprob
    from ayaka.core.types import RequestId, TokenId
    from ayaka.kvcache.manager import KVCacheManager
    from ayaka.scheduler.queue import RequestQueue
    from ayaka.scheduler.slo_admission import AdmissionGate


__all__ = ["InFlight", "Roster", "timeout_error"]


@dataclass(frozen=True, slots=True)
class InFlight:
    """What the scheduler remembers about the step it handed out, to check the answer against."""

    step_id: int
    mode: ForwardMode
    request_ids: tuple[RequestId, ...]
    rows: tuple[int, ...]
    max_queue_delay: float = 0.0
    #: Before the step's answer, each request was moved one token on, with a placeholder as its
    #: pending token, so the next step could be planned (:meth:`Scheduler.run_ahead`); ``prior``
    #: holds the pending tokens it replaced.
    advanced: bool = False
    prior: tuple[TokenId | None, ...] = ()
    prefill_count: int = 0
    request_id_set: frozenset[RequestId] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id_set", frozenset(self.request_ids))


class Roster:
    """Every request that has not finished, and the one way each of them ends.

    It owns the live, running and awaiting-release sets and the pending events, and every end of a
    request goes through :meth:`finish`: reason, KV, batch row, last event. The sets are never
    rebound, so the scheduler may hold references to them.

    ``gate``, when given, is told of every end and every preemption.
    """

    def __init__(
        self, kv: KVCacheManager, queue: RequestQueue, *, gate: AdmissionGate | None = None
    ) -> None:
        self._kv = kv
        self._queue = queue
        self._gate = gate
        self.live: dict[RequestId, Request] = {}
        self.running: dict[RequestId, Request] = {}
        self.running_prefill: dict[RequestId, Request] = {}
        self.running_decode: dict[RequestId, Request] = {}
        self.preempted: OrderedDict[RequestId, Request] = OrderedDict()
        self.awaiting: dict[RequestId, Request] = {}
        self.inflight_refs: dict[RequestId, int] = {}
        self._deadline_requests: dict[RequestId, Request] = {}
        self.events: list[RequestEvent] = []
        # Ends, preemptions and frees since the last stats were taken.
        self.finished = 0
        self.aborted = 0
        self.failed = 0
        self.settled = 0
        self.preempted_step = 0

    def add(self, request: Request) -> None:
        """Record a newly queued request in ``live`` and deadline tracking."""
        request_id = request.request_id
        self.live[request_id] = request
        if request.deadline is not None:
            self._deadline_requests[request_id] = request

    def mark_running(self, request: Request) -> None:
        """Register a running request in ``running`` and its active phase map."""
        request_id = request.request_id
        self.running[request_id] = request
        if request.is_prefilling:
            self.running_decode.pop(request_id, None)
            self.running_prefill[request_id] = request
        else:
            self.running_prefill.pop(request_id, None)
            self.running_decode[request_id] = request

    def mark_decode(self, request_id: RequestId) -> None:
        """Move a running request from prefill tracking to decode tracking."""
        request = self.running_prefill.pop(request_id, None)
        if request is not None:
            self.running_decode[request_id] = request
        elif request_id in self.running:
            self.running_decode[request_id] = self.running[request_id]

    def take_counts(self) -> tuple[int, int, int, int, int]:
        """``(finished, aborted, failed, settled, preempted)`` since last call, then reset."""
        counts = (self.finished, self.aborted, self.failed, self.settled, self.preempted_step)
        self.finished = self.aborted = self.failed = self.settled = self.preempted_step = 0
        return counts

    def take_events(self) -> tuple[RequestEvent, ...]:
        events, self.events = self.events, []
        return tuple(events)

    def add_inflight(self, request_ids: Iterable[RequestId]) -> None:
        """Increment in-flight step references for every request in a newly issued step."""
        for request_id in request_ids:
            self.inflight_refs[request_id] = self.inflight_refs.get(request_id, 0) + 1

    def drop_inflight(self, request_ids: Iterable[RequestId]) -> None:
        """Decrement in-flight step references when a step finishes or is rolled back."""
        for request_id in request_ids:
            remaining = self.inflight_refs.get(request_id, 0) - 1
            if remaining <= 0:
                self.inflight_refs.pop(request_id, None)
            else:
                self.inflight_refs[request_id] = remaining

    def has_inflight(self, request_id: RequestId) -> bool:
        """Whether ``request_id`` is still referenced by at least one unretired in-flight step."""
        return self.inflight_refs.get(request_id, 0) > 0

    def release(self, request_ids: Collection[RequestId]) -> None:
        """Free the KV of finished requests listed as releasable once no step uses them."""
        for request_id in request_ids:
            if (
                not self.has_inflight(request_id)
                and self.awaiting.pop(request_id, None) is not None
            ):
                self._kv.free(request_id)
                self.settled += 1

    def finish(
        self,
        request: Request,
        reason: FinishReason,
        *,
        tokens: tuple[TokenId, ...] = (),
        stop_reason: TokenId | None = None,
        error: ErrorInfo | None = None,
        logprobs: tuple[TokenLogprob, ...] | None = None,
        release: bool,
        prediction: tuple[int, int] = (0, 0),
    ) -> None:
        """End a request: set the reason, free the KV and the row, queue the last event.

        Args:
            request: A waiting or running request.
            reason: Why it ended.
            tokens: Tokens emitted by the step that ended it.
            stop_reason: The stop token id, when a stop token ended it.
            error: Detail for ``ERROR``, ``TIMEOUT`` or a memory ``LENGTH``.
            logprobs: Logprobs of ``tokens``.
            release: Whether the KV may be freed now; if not it waits for the runner's release.
            prediction: The predicted-output tokens the ending step accepted and rejected.
        """
        request_id = request.request_id
        holds_kv = request.status is RequestStatus.RUNNING
        if request.status is RequestStatus.WAITING:
            self._queue.remove(request_id)
        elif request.status is RequestStatus.PREEMPTED:
            self.preempted.pop(request_id, None)
        request.move_to(RequestStatus.FINISHED)
        request.finish_reason = reason
        del self.live[request_id]
        if self._gate is not None:
            self._gate.ended(
                request_id,
                observe=reason in (FinishReason.STOP, FinishReason.LENGTH),
                output=(len(request.output), request.params.max_tokens),
            )
        self._deadline_requests.pop(request_id, None)
        self.running.pop(request_id, None)
        self.running_prefill.pop(request_id, None)
        self.running_decode.pop(request_id, None)
        if holds_kv:
            if release and not self.has_inflight(request_id):
                self._kv.free(request_id)
                self.settled += 1
            else:
                self.awaiting[request_id] = request
        if reason is FinishReason.CANCELLED:
            self.aborted += 1
        elif reason in (FinishReason.ERROR, FinishReason.TIMEOUT):
            self.failed += 1
        else:
            self.finished += 1
        self.events.append(
            RequestEvent(
                request_id=request_id,
                token_ids=tokens,
                finish_reason=reason,
                stop_reason=stop_reason,
                error=error,
                logprobs=logprobs,
                prompt_logprobs=request.take_prompt_logprobs(),
                cached_tokens=request.cached_tokens,
                cache_written_tokens=request.cache_written_tokens,
                accepted_prediction_tokens=prediction[0],
                rejected_prediction_tokens=prediction[1],
            )
        )

    def preempt(self, request: Request, *, now: float) -> None:
        """Evict a running request back to ``PREEMPTED`` and release all its KV blocks."""
        request_id = request.request_id
        self._kv.free(request_id)
        request.move_to(RequestStatus.PREEMPTED)
        self.running.pop(request_id, None)
        self.running_prefill.pop(request_id, None)
        self.running_decode.pop(request_id, None)
        request.row = -1
        request.computed = 0
        request.pending_state_restore = None
        request.resuming = True
        request.preempted_count += 1
        request.preempted_since = now
        self.preempted[request_id] = request
        if self._gate is not None:
            self._gate.backlog.start(
                request_id, left=PrefillWork.between(0, request.prefill_target)
            )
        self.preempted_step += 1
        self.settled += 1

    def expire(
        self,
        now: float,
        queue_timeout: float | None,
        preemption_timeout: float | None = None,
    ) -> None:
        """End waiting, running and preempted requests past their deadlines or timeouts."""
        if (
            queue_timeout is None
            and not self._deadline_requests
            and (preemption_timeout is None or not self.preempted)
        ):
            return
        if queue_timeout is not None and self._queue:
            for request in tuple(self._queue):
                waited = now - request.arrival > queue_timeout
                if waited or (request.deadline is not None and now > request.deadline):
                    self.finish(
                        request, FinishReason.TIMEOUT, error=timeout_error(request), release=True
                    )
        if self._deadline_requests:
            for request in tuple(self._deadline_requests.values()):
                if request.deadline is not None and now > request.deadline:
                    self.finish(
                        request, FinishReason.TIMEOUT, error=timeout_error(request), release=True
                    )
        if preemption_timeout is not None and self.preempted:
            for request in tuple(self.preempted.values()):
                if request.preempted_since is not None:
                    elapsed = request.preempted_seconds + max(0.0, now - request.preempted_since)
                    if elapsed > preemption_timeout:
                        self.finish(
                            request,
                            FinishReason.TIMEOUT,
                            error=preempted_timeout_error(request, elapsed),
                            release=True,
                        )

    def shed_stalled(self) -> None:
        """No running request could take its next rows: end the lowest-ranked one."""
        victim = select_victim(self.running.values(), "newest")
        self.finish(
            victim,
            FinishReason.LENGTH,
            error=CapacityError(
                f"the KV cache is full: request {victim.request_id!r} stopped at "
                f"{victim.computed} tokens and no running request can free memory; "
                "the limit is memory, not the model context"
            ).to_info(),
            release=True,
        )

    def shed_unservable_head(self) -> bool:
        """With nothing running, fail a head request that still cannot be admitted.

        Returns:
            ``True`` if a request was ended, so planning should be tried again.
        """
        head = self._queue.peek()
        if head is None or self.awaiting:
            return False
        self.finish(
            head,
            FinishReason.ERROR,
            error=CapacityError(
                f"request {head.request_id!r} cannot get KV room even with nothing else running"
            ).to_info(),
            release=True,
        )
        return True

    def shed_preempted_head(self) -> bool:
        """With nothing running, end a preempted head request that still cannot fit KV."""
        if not self.preempted or self.awaiting:
            return False
        head = next(iter(self.preempted.values()))
        self.finish(
            head,
            FinishReason.LENGTH,
            error=CapacityError(
                f"request {head.request_id!r} cannot re-acquire KV room after preemption"
            ).to_info(),
            release=True,
        )
        return True


def timeout_error(request: Request) -> ErrorInfo:
    """The error of a request that passed its deadline."""
    return RequestTimeout(f"request {request.request_id!r} passed its deadline").to_info()
