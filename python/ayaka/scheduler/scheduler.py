"""Which requests run in the next step, and what happens to them afterwards.

:class:`Scheduler` owns the waiting queue, the running set and the request state machine. It asks
the :class:`~ayaka.kvcache.manager.KVCacheManager` for room and commits what the runner reports;
it never touches a tensor and never calls a runner. The engine loop is one thread::

    step = scheduler.schedule(lookahead)      # None: nothing to do
    output = runner.execute(step)
    scheduler.update(output)
    events = scheduler.take_events()

A step is a prefill of one chunk per request or a decode of every ready request; with
``mixed_batches`` a prefill step also carries one row of every decoding request. KV pressure
watermarks pause new waiting admissions before exhaustion; when no running request can advance,
a victim is preempted by releasing its blocks and recomputing its prefix once capacity frees up,
or a single stalled request ends with ``LENGTH`` and a memory note.
Step-level out-of-memory failures preempt a victim or halve prefill chunks without crashing.

With a prefix cache, a request is matched when it leaves the queue, not when it arrives, so the
blocks it attaches cannot be evicted in between: its prefill starts after the matched tokens. After
every commit the request's newly full blocks are registered so later requests can attach them.
The sequences of a request with ``n > 1`` arrive as sibling requests; a sibling may wait in the
queue until the first one has prefilled the shared prompt (``blocked_on``), the one exception to
strict queue order, so it attaches the prompt instead of computing it again. The ``cache_aware``
policy is the other: of the first waiting requests it admits the one whose prompt prefix is most
in the prefix cache, so requests that share a prefix run while its blocks are still cached.

With asynchronous scheduling the engine keeps the device busy by planning a decode step before the
answer of the one in flight is back (:meth:`Scheduler.run_ahead`): every request of that step is
moved one token on, with a placeholder for the token the device is still sampling, and the next
step reads that token on the device. Its ``update`` puts the real token in the placeholder's place.
A request that ends there (a stop token, an abort) has also run in the next step; that step's
token for it is dropped, and its KV is freed when that step is answered too. Planning ahead never
admits, preempts or prefills: whenever any of that is due, the engine waits for the answer first.

Every :meth:`Scheduler.update` leaves a :class:`~ayaka.scheduler.stats.SchedulerStats` for
:meth:`Scheduler.take_stats`.

Every end of a request goes through one method of the roster (:mod:`ayaka.scheduler.roster`): it
sets the reason, frees the KV, releases the batch row and queues the last event.
"""

from __future__ import annotations

import time
from bisect import bisect_right
from collections import deque
from dataclasses import replace
from itertools import accumulate
from typing import TYPE_CHECKING, Final

from ayaka.core.errors import (
    CapacityError,
    EngineError,
    InvalidRequestError,
    OverloadedError,
)
from ayaka.core.types import FinishReason, ForwardMode
from ayaka.kvcache.inflight import InFlightPrefixTracker
from ayaka.kvcache.pressure import PressureLevel, PressureThresholds, evaluate_pressure
from ayaka.scheduler.composer import (
    MixedBudgetComposer,
    MixedPace,
    StepComposer,
    StrictSplitComposer,
)
from ayaka.scheduler.planning import (
    build_step_input,
    check_context,
    check_kv_capacity,
    grant_chunk,
    grant_rows,
    next_chunk,
    select_next_waiting,
    waits_for_inflight_prefix,
    waits_for_sibling,
)
from ayaka.scheduler.preemption import select_victim
from ayaka.scheduler.queue import RequestQueue, resolve_policy
from ayaka.scheduler.request import Request, RequestEvent, RequestStatus
from ayaka.scheduler.roster import InFlight, Roster, timeout_error
from ayaka.scheduler.slo_admission import AdmissionGate, OnlineLatencyModel, PrefillWork
from ayaka.scheduler.stats import SchedulerStats
from ayaka.scheduler.step import placeholder_token
from ayaka.scheduler.step_costs import StepCosts
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from ayaka.configs.scheduler import SchedulerConfig
    from ayaka.core.errors import ErrorInfo
    from ayaka.core.outputs import TokenLogprob
    from ayaka.core.request import TokenizedRequest
    from ayaka.core.types import RequestId, TokenId
    from ayaka.kvcache.manager import KVCacheManager
    from ayaka.scheduler.composer import StepStrategy
    from ayaka.scheduler.step import StepInput, StepOutput

__all__ = ["CACHE_AWARE_MAX_PASSES", "CACHE_AWARE_WINDOW", "Scheduler"]

#: Under the ``cache_aware`` policy, how many waiting requests at the head of the queue are
#: compared by their cached prefix.
CACHE_AWARE_WINDOW: Final = 16

#: Under the ``cache_aware`` policy, how often the oldest waiting request may be passed over
#: before it goes next whatever is cached.
CACHE_AWARE_MAX_PASSES: Final = 8


class Scheduler:
    """Admits requests, plans steps and applies their results.

    Args:
        config: Limits the user chose.
        kv: The cache manager. Its block table decides how many requests can run and how long one
            can get.
        max_model_len: The model's context length; ``None`` for no check.
        max_chunk_tokens: The memory-derived cap on a prefill step's tokens. The
            budget of a prefill step is ``min(config.max_tokens_per_step, max_chunk_tokens)``.
        eos_token_ids: Ids that end a request unless it sets ``ignore_eos``.
        queue_timeout: Seconds a request may wait in the queue before it times out; ``None`` for no
            limit.
        clock: A monotonic clock in seconds, injected so tests control time.

    Raises:
        TypeError: If a limit is not an ``int``.
        ValueError: If a limit is below 1.
    """

    def __init__(
        self,
        config: SchedulerConfig,
        kv: KVCacheManager,
        *,
        max_model_len: int | None = None,
        max_chunk_tokens: int | None = None,
        eos_token_ids: Collection[TokenId] = (),
        queue_timeout: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        composer: StepStrategy | None = None,
    ) -> None:
        if max_model_len is not None:
            require_int(max_model_len, "max_model_len", minimum=1)
        budget = config.max_tokens_per_step
        if max_chunk_tokens is not None:
            budget = min(budget, require_int(max_chunk_tokens, "max_chunk_tokens", minimum=1))
        rows = kv.table.max_requests
        self._config = config
        self._kv = kv
        self._max_model_len = max_model_len
        self._budget = budget
        self._effective_budget = budget
        self._thresholds = PressureThresholds(
            high=config.pressure_high, critical=config.pressure_critical
        )
        self._max_running = rows if config.max_running is None else min(config.max_running, rows)
        self._eos = frozenset(eos_token_ids)
        self._queue_timeout = queue_timeout
        self._clock = clock
        self._queue = RequestQueue(
            resolve_policy(config.policy),
            max_bypasses=config.max_bypasses if config.policy == "slo_slack" else None,
        )
        self._use_custom_composer = composer is not None or config.step_composer == "mixed_budget"
        self._order = StepComposer(config.max_consecutive_prefills)
        if composer is not None:
            resolved_composer: StepStrategy = composer
        elif config.step_composer == "mixed_budget":
            resolved_composer = MixedBudgetComposer(
                tpot_slo_ms=config.tpot_slo_ms,
                max_consecutive_prefills=config.max_consecutive_prefills,
                pressure_thresholds=self._thresholds,
                prefix_wait_timeout=config.prefix_wait_timeout,
                cache_aware=(config.policy == "cache_aware"),
                cache_aware_window=CACHE_AWARE_WINDOW,
                cache_aware_max_passes=CACHE_AWARE_MAX_PASSES,
            )
        else:
            resolved_composer = StrictSplitComposer(
                max_consecutive_prefills=config.max_consecutive_prefills,
                pressure_thresholds=self._thresholds,
                prefix_wait_timeout=config.prefix_wait_timeout,
                mixed_batches=config.mixed_batches,
                cache_aware=(config.policy == "cache_aware"),
                cache_aware_window=CACHE_AWARE_WINDOW,
                cache_aware_max_passes=CACHE_AWARE_MAX_PASSES,
            )
        self._composer: StepStrategy = resolved_composer
        self._latency = OnlineLatencyModel()
        self._step_costs = (
            resolved_composer.costs
            if isinstance(resolved_composer, MixedBudgetComposer)
            else StepCosts()
        )
        # Only when requests can be refused: nothing is counted otherwise.
        self._gate = (
            AdmissionGate(
                config,
                self._latency,
                token_budget=budget,
                max_running=self._max_running,
                block_size=kv.block_size,
                clock=clock,
                mixed_pace=self._mixed_pace,
            )
            if config.slo_admission
            else None
        )
        self._roster = Roster(kv, self._queue, gate=self._gate)
        # Aliases of the roster's dicts, which it never rebinds.
        self._requests = self._roster.live
        self._running = self._roster.running
        self._running_prefill = self._roster.running_prefill
        self._running_decode = self._roster.running_decode
        self._awaiting = self._roster.awaiting
        self._max_in_flight = config.max_in_flight
        # The steps handed out and not answered yet, oldest first.
        self._flights: deque[InFlight] = deque()
        self._last_flight_slot: dict[RequestId, tuple[int, int]] = {}
        self._steps = 0
        self._prefill_streak = 0
        self._admit_delay = 0.0
        self._oom_recoveries = 0
        self._inflight_prefixes = InFlightPrefixTracker()
        # The minimal step that ran out of memory once and is retried before it fails.
        self._oom_retried: tuple[RequestId, ...] | None = None
        self._stats: SchedulerStats | None = None

    # -- reading ---------------------------------------------------------------------------

    @property
    def max_running(self) -> int:
        """Most requests that run at once: the config limit, capped by the block table rows."""
        return self._max_running

    @property
    def latency(self) -> OnlineLatencyModel:
        """The measured step costs; the engine feeds it, and ``slo_slack`` reads it."""
        return self._latency

    @property
    def composer(self) -> StepStrategy:
        """Active step composition strategy."""
        return self._composer

    @property
    def step_costs(self) -> StepCosts:
        """What steps cost by their size; the engine feeds it, ``mixed_budget`` reads it."""
        return self._step_costs

    def _mixed_pace(self) -> MixedPace | None:
        if not isinstance(self._composer, MixedBudgetComposer):
            return None
        return self._composer.pace(self._roster, self._budget, self._max_model_len)

    @property
    def token_budget(self) -> int:
        """Most tokens one prefill step carries."""
        return self._budget

    @property
    def num_waiting(self) -> int:
        """Requests in the queue."""
        return len(self._queue)

    @property
    def num_running(self) -> int:
        """Requests that hold KV and have not finished."""
        return len(self._running)

    @property
    def num_preempted(self) -> int:
        """Requests currently preempted and waiting to resume."""
        return len(self._roster.preempted)

    @property
    def pressure_level(self) -> PressureLevel:
        """Current KV cache pressure watermark."""
        return evaluate_pressure(self._kv.utilization, self._thresholds)

    @property
    def num_awaiting_release(self) -> int:
        """Finished requests whose KV waits for the runner to release them."""
        return len(self._awaiting)

    @property
    def has_unfinished(self) -> bool:
        """Whether any request is waiting or running."""
        return bool(self._requests)

    @property
    def in_flight(self) -> bool:
        """Whether at least one step was handed out and its ``update`` has not come yet."""
        return bool(self._flights)

    @property
    def num_in_flight(self) -> int:
        """Number of steps currently in flight awaiting :meth:`update`."""
        return len(self._flights)

    @property
    def max_in_flight(self) -> int:
        """Maximum concurrent in-flight steps allowed (1 = synchronous, >= 2 = overlap)."""
        return self._max_in_flight

    def get(self, request_id: RequestId) -> Request | None:
        """The live record of a request that has not finished; do not change it."""
        return self._requests.get(request_id)

    def take_events(self) -> tuple[RequestEvent, ...]:
        """Return the events since the last call, oldest first, and forget them."""
        return self._roster.take_events()

    def take_stats(self) -> SchedulerStats | None:
        """The counts of the last :meth:`update`, once; ``None`` if no step ran since."""
        stats, self._stats = self._stats, None
        return stats

    # -- admission and abort ---------------------------------------------------------------

    def add_request(
        self,
        request: TokenizedRequest,
        *,
        deadline: float | None = None,
        blocked_on: RequestId | None = None,
        may_refuse: bool = True,
        waited: float = 0.0,
    ) -> None:
        """Queue a request, after the admission checks, in order, and before it holds anything.

        Args:
            request: A validated, tokenized request.
            deadline: Absolute clock reading after which the request times out; ``None`` for the
                request's own ``timeout_s``, if it has one.
            blocked_on: A sibling queued before this request (a sequence of the same ``n > 1``
                parent); this request is not admitted while that one is waiting or prefilling,
                so it can attach the shared prompt from the prefix cache.
            may_refuse: Whether ``slo_admission`` applies. The engine's own requests, and the
                further sequences of a request whose first one was admitted, are not refused.
            waited: Seconds since the caller sent the request; its own target and time limit
                count from then.

        Raises:
            InvalidRequestError: If the id is in use, the prompt and ``max_tokens`` exceed the
                model context, or the prompt exceeds the KV one request can get on this machine.
            OverloadedError: If the waiting queue is full, or with ``slo_admission`` if the first
                token is predicted to be late.
        """
        request_id = request.request_id
        if request_id in self._requests or request_id in self._awaiting:
            raise InvalidRequestError(f"request id {request_id!r} is already in use")
        check_context(request, self._max_model_len)
        check_kv_capacity(request, self._kv)
        if len(self._queue) >= self._config.max_waiting:
            raise OverloadedError(
                f"the waiting queue is full ({self._config.max_waiting} requests); retry later"
            )
        live = Request.from_tokenized(
            request,
            arrival=self._clock(),
            deadline=deadline,
            blocked_on=blocked_on,
            waited=waited,
        )
        if live.ttft_target is None and self._config.default_ttft_slo_ms is not None:
            live.ttft_target = live.arrival - waited + self._config.default_ttft_slo_ms / 1000.0
        if self._gate is not None or (
            self._config.policy == "slo_slack" and self._latency.prefill_samples
        ):
            if blocked_on is not None:
                # Sibling sequences share the first sibling's prefix; avoid O(n * L) rehashing.
                tail = min(live.prompt_length, self._kv.block_size)
                own = PrefillWork.between(live.prompt_length - tail, live.prompt_length)
            else:
                cached = 0
                if live.prefix_cache:
                    cached = self._kv.cached_prefix_tokens(live.prompt, live.cache_salt)
                own = PrefillWork.between(cached, live.prompt_length)
            live.prefill_seconds = self._latency.prefill_seconds(own)
            if self._gate is not None:
                output_seconds, others_late = self._share_output_time(live)
                self._gate.admit(
                    request_id,
                    self._gate.load(
                        priority=live.priority,
                        own=own,
                        running=len(self._running),
                        preempted=len(self._roster.preempted),
                        decoding=bool(self._running_decode),
                        kv_utilization=self._kv.utilization,
                        pool_tokens=min(self._kv.usable_counts) * self._kv.block_size,
                        waited=waited,
                        time_left=None if live.deadline is None else live.deadline - live.arrival,
                        output_seconds=output_seconds,
                        others_late=others_late,
                    ),
                    priority=live.priority,
                    ttft_slo_ms=request.ttft_slo_ms,
                    may_refuse=may_refuse,
                    sibling=blocked_on is not None,
                )
        self._roster.add(live)
        self._queue.push(live)

    def _share_output_time(self, request: Request) -> tuple[float | None, float]:
        """What becomes of outputs without a target if ``request`` joins them.

        Requests with a target go first, and the others share what is left. Returns the seconds
        that the output of ``request`` takes then, and by how many it makes another one miss its
        time limit that would have kept it. ``(None, 0.0)`` if ``request`` has a target or no
        token limit, or if nothing held requests like it back lately.
        """
        composer = self._composer
        share = self._latency.output_share
        if (
            not isinstance(composer, MixedBudgetComposer)
            or composer.tpot_slo_ms is not None
            or request.tbt_slo_ms is not None
            or request.params.max_tokens is None
            or share is None
        ):
            return None, 0.0
        others = [
            (share * other.tokens_left(self._max_model_len), other.deadline)
            for other in self._requests.values()
            if other.tbt_slo_ms is None
        ]
        before = composer.others_rate(len(others))
        after = composer.others_rate(len(others) + 1)
        alone = composer.others_rate(len(others) + 1, context=request.prompt_length)
        if before is None or after is None or alone is None:
            return None, 0.0
        lengths = sorted(left for left, _ in others)
        totals = (0.0, *accumulate(lengths))

        def until(tokens: float) -> float:
            """Tokens given out until the one with ``tokens`` is done: each gets one in turn."""
            shorter = bisect_right(lengths, tokens)
            return totals[shorter] + tokens * (len(lengths) - shorter)

        own = share * request.params.max_tokens
        late = 0.0
        for left, deadline in others:
            if deadline is None:
                continue
            time_left = deadline - request.arrival
            if until(left) / before <= time_left:
                late = max(late, (until(left) + min(left, own)) / after - time_left)
        return (until(own) + own) / alone, late

    def abort(self, request_id: RequestId, reason: FinishReason = FinishReason.CANCELLED) -> bool:
        """End a request from outside: a cancel, or a stop the engine decided.

        A request outside the step in flight ends now and frees its KV. One inside it is marked and
        ends at the ``update`` of that step, so no block is freed while a kernel may still read it.
        The engine uses ``FinishReason.STOP`` for a stop string it matched on the decoded text.

        Returns:
            ``False`` if the request is unknown or already finished.
        """
        request = self._requests.get(request_id)
        if request is None:
            return False
        if any(request_id in flight.request_id_set for flight in self._flights):
            if request.abort_reason is None:
                request.abort_reason = reason
            return True
        self._inflight_prefixes.complete(request_id)
        self._roster.finish(request, reason, release=True)
        return True

    # -- schedule --------------------------------------------------------------------------

    def schedule(self, lookahead: Mapping[RequestId, int] | None = None) -> StepInput | None:
        """Plan the next step, or return ``None`` when there is nothing to run.

        The order is: expire requests that ran out of time, then continue a prefill that
        is half done, else admit waiting requests, else decode every ready request. After
        ``max_consecutive_prefills`` prefill steps in a row, one decode step goes first while
        requests are decoding. Admission is strictly in queue order: a request that does not fit
        is never skipped for a smaller one behind it.

        Args:
            lookahead: Extra decode rows per request (``k``), which the execution layer asks the
                speculative layer for. The scheduler reserves ``1 + k`` rows, falls back to 1 when
                they do not fit, and caps ``k`` by what the request may still generate.

        Raises:
            EngineError: If the previous step has not been updated.
        """
        if len(self._flights) >= self._max_in_flight:
            raise EngineError("schedule() called while a step is in flight; call update() first")
        extra = lookahead or {}
        if self._flights:
            # Overlap barrier: speculative VERIFY steps require synchronous drain first.
            if any(f.mode is ForwardMode.VERIFY for f in self._flights) or any(
                v > 0 for v in extra.values()
            ):
                return None
            return self._plan({})
        self._roster.expire(self._clock(), self._queue_timeout, self._config.preemption_timeout)
        while True:
            step = self._plan(extra)
            if step is not None:
                return step
            if len(self._running) > 1:
                victim = select_victim(self._running.values(), self._config.preemption_policy)
                self._roster.preempt(victim, now=self._clock())
            elif self._running:
                self._roster.shed_stalled()
            elif self._roster.shed_preempted_head():
                continue
            elif not self._roster.shed_unservable_head():
                return None

    def _plan(self, lookahead: Mapping[RequestId, int]) -> StepInput | None:
        if self._use_custom_composer or self._config.max_in_flight > 1:
            composed = self._composer.compose(
                roster=self._roster,
                queue=self._queue,
                kv=self._kv,
                inflight_prefixes=self._inflight_prefixes,
                budget=self._effective_budget,
                max_running=self._max_running,
                max_model_len=self._max_model_len,
                lookahead=lookahead,
                now=self._clock(),
                prefill_streak=self._prefill_streak,
            )
            if composed is None:
                return None
            self._admit_delay = max(self._admit_delay, composed.admit_delay)
            self._prefill_streak = composed.next_prefill_streak
            return self._issue(
                composed.mode,
                composed.entries,
                prefill_count=composed.prefill_count,
            )
        ready = bool(self._running_decode)
        return self._order.compose(
            decode_ready=ready,
            prefill_streak=self._prefill_streak,
            lookahead=lookahead,
            mixed=self._plan_mixed if ready and self._mixes() else None,
            prefill=self._plan_prefill,
            decode=self._plan_decode,
        )

    def _mixes(self) -> bool:
        """Whether decode rows may share a step with prefill chunks now.

        Mixed steps defer any proposed drafts and consume only the pending token.
        Recurrent state and image positions still require separate steps.
        """
        return (
            self._config.mixed_batches
            and self._kv.state_slots is None
            and not any(r.images for r in self._running.values())
        )

    def defer_drafts(self) -> bool:
        """Avoid a draft forward when mixed prefill can use the pending decode rows.

        This is a hint only. If KV pressure prevents mixing, plain decode remains valid.
        """
        if self._use_custom_composer:
            composer_mixes = isinstance(self._composer, MixedBudgetComposer) or bool(
                getattr(self._composer, "mixed_batches", False)
            )
        else:
            composer_mixes = self._config.mixed_batches
        return (
            composer_mixes
            and 0 < len(self._running_decode) < self._effective_budget
            and self._kv.state_slots is None
            and not any(r.images for r in self._running.values())
            and self._has_prefill_work()
        )

    def _has_prefill_work(self) -> bool:
        return (
            bool(self._running_prefill)
            or any(not r.images for r in self._roster.preempted.values())
            or self._queue.peek() is not None
        )

    def _plan_mixed(self) -> StepInput | None:
        """One prefill step that also carries a row for every decoding request.

        The decoding requests come first and take one token of the budget each; prefill chunks
        fill the rest. With no chunk to add, there is nothing to mix and the plain steps decide.
        """
        decoding = [r for r in self._running_decode.values() if r.pending is not None]
        if not decoding:
            return None
        if not self._has_prefill_work():
            return None
        entries: list[tuple[Request, int, tuple[TokenId, ...], bool]] = []
        for request in decoding:
            assert request.pending is not None  # noqa: S101  # filtered above
            if grant_rows(self._kv, request, 0, request.tokens_left(self._max_model_len)):
                entries.append((request, 1, (request.pending,), True))
        if not entries:
            return None
        budget = self._effective_budget - len(entries)
        if budget <= 0:
            return None
        chunks = self._prefill_chunks(budget, allow_images=False)
        if not chunks:
            return None
        self._prefill_streak = 0
        return self._issue(ForwardMode.PREFILL, [*entries, *self._chunk_entries(chunks)])

    def _plan_prefill(self) -> StepInput | None:
        chunks = self._prefill_chunks(self._effective_budget)
        if not chunks:
            return None
        self._prefill_streak += 1
        return self._issue(ForwardMode.PREFILL, self._chunk_entries(chunks))

    @staticmethod
    def _chunk_entries(
        chunks: list[tuple[Request, int]],
    ) -> list[tuple[Request, int, tuple[TokenId, ...], bool]]:
        return [
            (
                r,
                size,
                r.tokens_between(r.computed, r.computed + size),
                r.computed + size >= r.prefill_target,
            )
            for r, size in chunks
        ]

    def _prefill_chunks(
        self, budget: int, *, allow_images: bool = True
    ) -> list[tuple[Request, int]]:
        """Continue the prefills that are half done, else resume or admit requests, in budget."""
        chunks: list[tuple[Request, int]] = []
        if self._running_prefill:
            block_size = self._kv.block_size
            for request in self._running_prefill.values():
                if budget <= 0:
                    break
                if not allow_images and request.images:
                    continue
                chunk = next_chunk(
                    request.prefill_target,
                    request.computed,
                    budget,
                    block_size,
                    request.image_spans,
                )
                size = grant_chunk(self._kv, request, chunk)
                if size:
                    chunks.append((request, size))
                    budget -= size
        else:
            now = self._clock()
            while self._roster.preempted and budget > 0 and len(self._running) < self._max_running:
                resuming = next(iter(self._roster.preempted.values()))
                if not allow_images and resuming.images:
                    break
                tokens = resuming.prefill_tokens()
                if (
                    self._running
                    and resuming.prefix_cache
                    and not self._kv.prepare_disk_prefix(tokens, resuming.cache_salt)
                ):
                    break
                match = (
                    self._kv.match_and_promote_prefix(tokens, resuming.cache_salt)
                    if resuming.prefix_cache
                    else None
                )
                start = match.num_tokens if match is not None else 0
                size = grant_chunk(
                    self._kv,
                    resuming,
                    next_chunk(
                        resuming.prefill_target,
                        start,
                        budget,
                        self._kv.block_size,
                        resuming.image_spans,
                    ),
                    match,
                )
                if not size:
                    break
                self._roster.preempted.popitem(last=False)
                resuming.computed = start
                resuming.pending_state_restore = (
                    match.checkpoint_digest if match is not None and match.num_tokens > 0 else None
                )
                if resuming.preempted_since is not None:
                    resuming.preempted_seconds += max(0.0, now - resuming.preempted_since)
                    resuming.preempted_since = None
                resuming.row = self._kv.table.row_of(resuming.request_id)
                resuming.move_to(RequestStatus.RUNNING)
                self._roster.mark_running(resuming)
                chunks.append((resuming, size))
                budget -= size
            while (
                not self._roster.preempted and budget > 0 and len(self._running) < self._max_running
            ):
                if self._running and self.pressure_level is not PressureLevel.NORMAL:
                    break
                head, passed = self._next_waiting(allow_images=allow_images)
                if (
                    head is None
                    or self._waits_for_sibling(head)
                    or (not allow_images and head.images)
                ):
                    break
                if (
                    self._running
                    and head.prefix_cache
                    and not self._kv.prepare_disk_prefix(head.prompt, head.cache_salt)
                ):
                    break
                match = (
                    self._kv.match_and_promote_prefix(head.prompt, head.cache_salt)
                    if head.prefix_cache
                    else None
                )
                if waits_for_inflight_prefix(
                    head,
                    match,
                    now,
                    inflight_prefixes=self._inflight_prefixes,
                    requests=self._requests,
                    timeout=self._config.prefix_wait_timeout,
                ):
                    break
                start = match.num_tokens if match is not None else 0
                size = grant_chunk(
                    self._kv,
                    head,
                    next_chunk(
                        head.prompt_length, start, budget, self._kv.block_size, head.image_spans
                    ),
                    match,
                )
                if not size:
                    break
                head.computed = head.cached_tokens = start
                head.pending_state_restore = (
                    match.checkpoint_digest if match is not None and match.num_tokens > 0 else None
                )
                head.blocked_on = None
                self._admit_delay = max(self._admit_delay, now - head.arrival)
                if self._config.policy == "cache_aware":
                    self._queue.remove(head.request_id)
                else:
                    self._queue.pop()
                for earlier in passed:
                    if not self._waits_for_sibling(earlier):
                        earlier.passed_over += 1
                head.row = self._kv.table.row_of(head.request_id)
                head.move_to(RequestStatus.RUNNING)
                self._roster.mark_running(head)
                if match is not None and match.digests[match.num_blocks :]:
                    self._inflight_prefixes.register(
                        head.request_id, match.digests[match.num_blocks :]
                    )
                chunks.append((head, size))
                budget -= size
        return chunks

    def _next_waiting(self, *, allow_images: bool = True) -> tuple[Request | None, list[Request]]:
        """The waiting request to admit next, and the earlier ones it goes ahead of.

        Under ``cache_aware`` it is, of the first :data:`CACHE_AWARE_WINDOW` waiting requests,
        the one with the most prompt tokens in the prefix cache (the earliest on a tie). The
        oldest goes first anyway once it was passed over :data:`CACHE_AWARE_MAX_PASSES` times, so
        a prompt nothing shares still runs. Looking up changes nothing in the cache.
        """
        return select_next_waiting(
            queue=self._queue,
            roster=self._roster,
            kv=self._kv,
            cache_aware=(self._config.policy == "cache_aware"),
            allow_images=allow_images,
            window=CACHE_AWARE_WINDOW,
            max_passes=CACHE_AWARE_MAX_PASSES,
        )

    def _waits_for_sibling(self, request: Request) -> bool:
        """Whether a sibling this request waits for is still queued, preempted or prefilling."""
        return waits_for_sibling(self._roster, request)

    def _plan_decode(self, lookahead: Mapping[RequestId, int]) -> StepInput | None:
        entries: list[tuple[Request, int, tuple[TokenId, ...], bool]] = []
        for request in self._running_decode.values():
            if request.pending is None:
                continue
            rows = grant_rows(
                self._kv,
                request,
                lookahead.get(request.request_id, 0),
                request.tokens_left(self._max_model_len),
            )
            if rows:
                entries.append((request, rows, (request.pending,), True))
        if not entries:
            return None
        self._prefill_streak = 0
        mode = (
            ForwardMode.VERIFY if any(rows > 1 for _, rows, _, _ in entries) else ForwardMode.DECODE
        )
        return self._issue(mode, entries)

    def _issue(
        self,
        mode: ForwardMode,
        entries: Sequence[tuple[Request, int, tuple[TokenId, ...], bool]],
        *,
        prefill_count: int | None = None,
    ) -> StepInput:
        """Freeze the entries into a ``StepInput`` and remember it as a step in flight."""
        self._steps += 1
        resolved_prefill = (
            prefill_count
            if prefill_count is not None
            else (len(entries) if mode is ForwardMode.PREFILL else 0)
        )
        sources: list[tuple[int, int] | None] = []
        has_chained = False
        for index, (req, _rows, _known, _need_logits) in enumerate(entries):
            is_decode_entry = mode in (ForwardMode.DECODE, ForwardMode.VERIFY) or (
                mode is ForwardMode.MIXED and index >= resolved_prefill
            )
            prev = self._last_flight_slot.get(req.request_id) if is_decode_entry else None
            if prev is not None and req.inflight_rows > 0:
                sources.append(prev)
                has_chained = True
            else:
                sources.append(None)
        step = build_step_input(
            self._steps,
            mode,
            entries,
            self._kv,
            prefill_count=prefill_count,
            prev_token_sources=tuple(sources) if has_chained else (),
        )
        sampled_cursor = 0
        for req, rows, _known, need_logits in entries:
            req.inflight_rows += rows
            if need_logits:
                self._last_flight_slot[req.request_id] = (step.step_id, sampled_cursor)
                sampled_cursor += rows if mode is ForwardMode.VERIFY else 1
        if self._gate is not None:
            for index, (req, _rows, _known, _need_logits) in enumerate(entries):
                if index < resolved_prefill and req.is_prefilling:
                    self._gate.planned(
                        req.request_id,
                        left=PrefillWork.between(
                            req.computed + req.inflight_rows, req.prefill_target
                        ),
                    )
        self._roster.add_inflight(step.request_ids)
        self._flights.append(
            InFlight(
                step_id=step.step_id,
                mode=mode,
                request_ids=step.request_ids,
                rows=step.rows_per_request,
                max_queue_delay=self._admit_delay,
                prefill_count=step.prefill_count,
            )
        )
        self._admit_delay = 0.0
        return step

    # -- planning ahead --------------------------------------------------------------------

    def run_ahead(self, can_run: Callable[[RequestId], bool]) -> StepInput | None:
        """Plan the next decode step while the decode step in flight still runs.

        Every request of the step in flight is moved one token on: its pending token becomes a
        placeholder for the token the step is sampling, and the KV row the step computes is
        committed. The next step then gives each request that can still emit a token its next row.
        Nothing is planned ahead (and nothing changes) unless the step in flight is a plain decode
        step, nothing waits to be admitted or resumed, every running request is in that step and
        ``can_run`` accepts each of them; then the engine waits for the answer and calls
        :meth:`schedule`.

        Args:
            can_run: Whether a request may run before its last token is known: the runner says no
                for one whose sampling needs the token on the host (a penalty, a constraint).

        Returns:
            The next step, now in flight behind the first, or ``None``.
        """
        if len(self._flights) != 1 or self._flights[0].advanced:
            return None
        flight = self._flights[0]
        if flight.mode is not ForwardMode.DECODE or any(rows != 1 for rows in flight.rows):
            return None
        if self._queue or self._roster.preempted or self._kv.state_slots is not None:
            return None
        if any(request_id not in flight.request_id_set for request_id in self._running):
            return None
        requests: list[Request] = []
        for request_id in flight.request_ids:
            request = self._requests.get(request_id)
            if request is None or request.images or not can_run(request_id):
                return None
            requests.append(request)
        prior: list[TokenId | None] = []
        for index, request in enumerate(requests):
            prior.append(request.pending)
            self._kv.commit(request.request_id, 1)
            request.computed += 1
            request.inflight_rows = max(0, request.inflight_rows - 1)
            token = placeholder_token(index)
            request.output.append(token)
            request.pending = token
        self._flights[0] = replace(flight, advanced=True, prior=tuple(prior))
        now = self._clock()
        entries: list[tuple[Request, int, tuple[TokenId, ...], bool]] = []
        for index, request in enumerate(requests):
            left = request.tokens_left(self._max_model_len)
            if (
                self._at_length_limit(request)
                or request.abort_reason is not None
                or (request.deadline is not None and now > request.deadline)
                or request.computed >= self._kv.max_tokens_per_request
            ):
                continue  # it ends at the answer of the step in flight
            if grant_rows(self._kv, request, 0, left):
                entries.append((request, 1, (placeholder_token(index),), True))
        if not entries:
            self.retreat()
            return None
        self._prefill_streak = 0
        return self._issue(ForwardMode.DECODE, entries)

    def _at_length_limit(self, request: Request) -> bool:
        """Whether the token in place of the placeholder will be the request's last by length."""
        emitted = len(request.output)
        params = request.params
        if params.max_tokens is not None and emitted >= params.max_tokens:
            return True
        limit = self._max_model_len
        return limit is not None and len(request.prompt) + emitted >= limit

    def retreat(self) -> None:
        """Undo what :meth:`run_ahead` did to the requests of the oldest step in flight.

        For a step whose answer is an error: the requests go back to their pending token and
        their last committed row, so the error is handled as if nothing was planned ahead. Drop
        the step planned ahead first (:meth:`drop_ahead`).
        """
        if not self._flights or not self._flights[0].advanced:
            return
        if len(self._flights) != 1:
            raise EngineError("drop the planned step before retreating")
        flight = self._flights[0]
        pending: list[tuple[int, Request]] = []
        for index, request_id in enumerate(flight.request_ids):
            request = self._requests.get(request_id)
            if request is None:
                continue
            pending.append((index, request))
            if request.output[-1:] != [placeholder_token(index)]:
                raise EngineError(f"request {request_id!r} lost its placeholder token")
            committed = self._kv.num_committed(request_id)
            if committed < 1 or committed != request.computed:
                raise EngineError(f"request {request_id!r} has inconsistent committed KV length")
        for index, request in pending:
            request_id = request.request_id
            request.output.pop()
            request.pending = flight.prior[index]
            request.computed -= 1
            request.inflight_rows += 1
            self._kv.uncommit(request_id, 1)
        self._flights[0] = replace(flight, advanced=False, prior=())

    def drop_ahead(self, step_id: int) -> None:
        """Forget the step planned ahead, whose answer will not be used.

        The rows it was given stay reserved for the requests, and nothing it computed was
        committed, so the requests are where the step before left them.

        Raises:
            EngineError: If ``step_id`` is not the newest of two steps in flight.
        """
        if len(self._flights) != 2 or self._flights[-1].step_id != step_id:
            raise EngineError(f"step {step_id} is not a step planned ahead")
        dropped = self._flights.pop()
        self._roster.drop_inflight(dropped.request_ids)
        for index, request_id in enumerate(dropped.request_ids):
            if self._last_flight_slot.get(request_id) == (dropped.step_id, index):
                self._last_flight_slot.pop(request_id, None)
            live = self._requests.get(request_id)
            if live is not None:
                live.inflight_rows = max(0, live.inflight_rows - dropped.rows[index])

    # -- update ----------------------------------------------------------------------------

    def update(self, output: StepOutput) -> None:
        """Apply the runner's answer: commit tokens, emit them, end the requests that are done.

        Tokens are cut at the first stop token and at the request's length limits.
        A request ends at this call for a stop, a length limit, the KV limit of this machine, a
        deadline, a pending abort or a step error. Its KV is freed here if ``output.releasable``
        lists it, otherwise when a later output does.

        Raises:
            EngineError: If no step is in flight, the output answers another step, or the runner
                returned a token count the step cannot have produced.
        """
        if not self._flights:
            raise EngineError("update() called without a step in flight")
        flight = self._flights[0]
        if output.step_id != flight.step_id or output.request_ids != flight.request_ids:
            raise EngineError(
                f"update() got an answer for step {output.step_id} {output.request_ids}, "
                f"but step {flight.step_id} {flight.request_ids} is in flight"
            )
        if output.error is None:
            self._oom_retried = None
        if flight.advanced and output.error is not None:
            raise EngineError("an error answer for a step planned ahead of: call retreat() first")
        self._flights.popleft()
        self._roster.drop_inflight(flight.request_ids)
        for index, request_id in enumerate(flight.request_ids):
            last_slot = self._last_flight_slot.get(request_id)
            if last_slot is not None and last_slot[0] == flight.step_id:
                self._last_flight_slot.pop(request_id, None)
            live = self._requests.get(request_id)
            if live is not None and not flight.advanced:
                live.inflight_rows = max(0, live.inflight_rows - flight.rows[index])
        # A request in a later step keeps its KV until that step is answered too.
        base_releasable = (
            flight.request_id_set if output.releasable is None else frozenset(output.releasable)
        )
        if self._flights:
            later: set[RequestId] = set()
            for step in self._flights:
                later.update(step.request_id_set)
            releasable = base_releasable - later
        else:
            releasable = base_releasable
        self._roster.release(releasable)
        now = self._clock()
        emitted = 0
        for index, request_id in enumerate(flight.request_ids):
            request = self._requests.get(request_id)
            if request is None:
                # Request already finished in an earlier overlapped step: discard extra tokens
                # and free its KV once this final referencing step retires.
                if request_id in releasable:
                    self._roster.release((request_id,))
                continue
            emitted += self._apply(
                request,
                flight,
                index,
                output,
                now,
                release=request_id in releasable,
            )
        if output.error is None and self._effective_budget < self._budget:
            self._effective_budget = min(self._budget, self._effective_budget * 2)
        self._record_stats(flight, scheduled_tokens=sum(flight.rows), emitted=emitted)

    def recover_from_oom(self, error: ErrorInfo) -> bool:
        """Recover from a step-level out-of-memory error without crashing the engine.

        Preempts a victim when multiple requests ran, halves the prefill chunk
        budget when a large prefill chunk failed, retries a minimal step once (the
        runner has released the allocator's cache, which often frees what a transient
        OOM needed), and fails the single minimal request only when that retry runs out
        of memory too. Returns ``True`` if the batch was reduced or retried without
        failing a request, ``False`` if the minimal request was ended with ``error``.
        """
        if not self._flights:
            raise EngineError("recover_from_oom() called without a step in flight")
        if self._flights[0].advanced:
            raise EngineError(
                "recover_from_oom() needs exactly one step in flight, not planned ahead of"
            )
        flight = self._flights.popleft()
        rolled_back = [flight, *self._flights]
        self._flights.clear()
        for pending in rolled_back:
            self._roster.drop_inflight(pending.request_ids)
            for index, request_id in enumerate(pending.request_ids):
                if self._last_flight_slot.get(request_id) == (pending.step_id, index):
                    self._last_flight_slot.pop(request_id, None)
                live = self._requests.get(request_id)
                if live is not None:
                    live.inflight_rows = max(0, live.inflight_rows - pending.rows[index])
                elif request_id in self._awaiting:
                    self._roster.release((request_id,))
        self._roster.release(flight.request_ids)
        self._oom_recoveries += 1
        recovered = True
        if len(self._running) > 1:
            victim = select_victim(self._running.values(), self._config.preemption_policy)
            self._inflight_prefixes.complete(victim.request_id)
            self._roster.preempt(victim, now=self._clock())
            if flight.mode in (ForwardMode.PREFILL, ForwardMode.MIXED) and (
                max(flight.rows) > self._kv.block_size
            ):
                self._effective_budget = max(self._kv.block_size, max(flight.rows) // 2)
        elif (
            len(self._running) == 1
            and flight.mode in (ForwardMode.PREFILL, ForwardMode.MIXED)
            and max(flight.rows) > self._kv.block_size
        ):
            self._effective_budget = max(self._kv.block_size, max(flight.rows) // 2)
        elif self._oom_retried != flight.request_ids:
            self._oom_retried = flight.request_ids  # once: the next OOM of this step fails it
        else:
            recovered = False
            self._oom_retried = None
            self._effective_budget = self._budget
            for request_id in flight.request_ids:
                self._inflight_prefixes.complete(request_id)
                request = self._requests.get(request_id)
                if request is not None:
                    self._roster.finish(request, FinishReason.ERROR, error=error, release=True)
        if self._gate is not None:
            restored: set[RequestId] = set()
            for pending in rolled_back:
                for request_id in pending.request_ids:
                    if request_id in restored:
                        continue
                    restored.add(request_id)
                    live = self._requests.get(request_id)
                    if (
                        live is not None
                        and live.status is RequestStatus.RUNNING
                        and live.is_prefilling
                    ):
                        self._gate.backlog.start(
                            request_id,
                            left=PrefillWork.between(live.computed, live.prefill_target),
                        )
        self._record_stats(flight, scheduled_tokens=0, emitted=0)
        return recovered

    def _record_stats(self, flight: InFlight, *, scheduled_tokens: int, emitted: int) -> None:
        finished, aborted, failed, settled, preempted = self._roster.take_counts()
        oom_recoveries, self._oom_recoveries = self._oom_recoveries, 0
        self._stats = SchedulerStats(
            step_id=flight.step_id,
            mode=flight.mode,
            num_running=len(self._running),
            num_waiting=len(self._queue),
            num_preempted=preempted,
            num_scheduled_tokens=scheduled_tokens,
            num_new_tokens=emitted,
            num_finished=finished,
            num_aborted=aborted,
            num_failed=failed,
            num_settled=settled,
            prefill_streak=self._prefill_streak,
            max_queue_delay=flight.max_queue_delay,
            kv_free_blocks=self._kv.free_counts,
            pressure_level=str(self.pressure_level),
            num_oom_recoveries=oom_recoveries,
        )

    def _apply(
        self,
        request: Request,
        flight: InFlight,
        index: int,
        output: StepOutput,
        now: float,
        *,
        release: bool,
    ) -> int:
        """Apply one request's answer; returns the tokens it emitted."""
        if output.error is not None:
            self._inflight_prefixes.complete(request.request_id)
            self._roster.finish(request, FinishReason.ERROR, error=output.error, release=release)
            return 0
        produced = output.tokens[index]
        rows = flight.rows[index]
        emitted: tuple[TokenId, ...] = ()
        reason: FinishReason | None = None
        stop: TokenId | None = None
        is_prefill_entry = flight.mode is ForwardMode.PREFILL or (
            flight.mode is ForwardMode.MIXED and index < flight.prefill_count
        )
        if is_prefill_entry:
            if output.prompt_logprobs and output.prompt_logprobs[index]:
                request.record_prompt_logprobs(request.computed, output.prompt_logprobs[index])
            self._kv.commit(request.request_id, rows)
            request.computed += rows
            self._cache_full_blocks(request)
            if request.is_prefilling and produced:
                raise EngineError(f"request {request.request_id!r}: a prefill chunk emitted tokens")
            if not request.is_prefilling:
                self._inflight_prefixes.complete(request.request_id)
                request.resuming = False
                if len(produced) != 1:
                    raise EngineError(
                        f"request {request.request_id!r}: the last prefill chunk must emit one "
                        f"token, got {len(produced)}"
                    )
                emitted, reason, stop = request.accept(produced, self._eos, self._max_model_len)
                self._roster.mark_decode(request.request_id)
        elif flight.advanced:
            # run_ahead() already committed the row and put a placeholder for this token.
            if len(produced) != 1 or request.output[-1:] != [placeholder_token(index)]:
                raise EngineError(
                    f"request {request.request_id!r}: a step planned ahead of did not answer "
                    "its placeholder with one token"
                )
            request.output.pop()
            request.pending = flight.prior[index]
            emitted, reason, stop = request.accept(produced, self._eos, self._max_model_len)
            self._cache_full_blocks(request)
        else:
            if not 1 <= len(produced) <= rows:
                raise EngineError(
                    f"request {request.request_id!r}: a decode step with {rows} rows emitted "
                    f"{len(produced)} tokens"
                )
            emitted, reason, stop = request.accept(produced, self._eos, self._max_model_len)
            self._kv.commit(request.request_id, len(emitted))
            request.computed += len(emitted)
            self._cache_full_blocks(request)
        error: ErrorInfo | None = None
        if reason is None:
            if request.computed >= self._kv.max_tokens_per_request:
                reason = FinishReason.LENGTH
                error = CapacityError(
                    f"request {request.request_id!r} reached the {request.computed} tokens of KV "
                    "one request can hold on this machine; the limit is memory, not the model "
                    "context"
                ).to_info()
            elif request.abort_reason is not None:
                reason = request.abort_reason
            elif request.deadline is not None and now > request.deadline:
                reason, error = FinishReason.TIMEOUT, timeout_error(request)
        logprobs: tuple[TokenLogprob, ...] | None = None
        if output.logprobs and output.logprobs[index] is not None:
            logprobs = (output.logprobs[index] or ())[: len(emitted)]
        accepted = output.spec_prediction_accepted
        pred_acc = min(accepted[index], max(0, len(emitted) - 1)) if accepted else 0
        pred_rej = output.spec_prediction_rejected[index] if output.spec_prediction_rejected else 0
        if reason is not None:
            self._roster.finish(
                request,
                reason,
                tokens=emitted,
                stop_reason=stop,
                error=error,
                logprobs=logprobs,
                release=release,
                prediction=(pred_acc, pred_rej),
            )
        elif emitted:
            self._roster.events.append(
                RequestEvent(
                    request_id=request.request_id,
                    token_ids=emitted,
                    logprobs=logprobs,
                    prompt_logprobs=request.take_prompt_logprobs(),
                    cached_tokens=request.cached_tokens,
                    cache_written_tokens=request.cache_written_tokens,
                    accepted_prediction_tokens=pred_acc,
                    rejected_prediction_tokens=pred_rej,
                )
            )
        return len(emitted)

    def _cache_full_blocks(self, request: Request) -> None:
        """Register the blocks the last commit filled, so later requests can attach them.

        The prompt's blocks are registered in a call of their own, so the blocks this request
        added to the cache from its prompt are counted (``cache_written_tokens``); the blocks
        of its output are registered too but are not prompt tokens.
        """
        registered, full = self._kv.cacheable_blocks(request.request_id)
        if full <= registered:
            return
        size = self._kv.block_size
        lookahead = self._kv.prefix_lookahead
        prompt_full = max(len(request.prompt) - lookahead, 0) // size
        prompt_end = min(prompt_full, full)
        if prompt_end > registered:
            added = self._kv.cache_blocks(
                request.request_id,
                request.tokens_between(registered * size, prompt_end * size + lookahead),
                snapshot=(prompt_end == prompt_full),
            )
            cap = max(0, len(request.prompt) - request.cached_tokens)
            request.cache_written_tokens = min(request.cache_written_tokens + added * size, cap)
            registered = prompt_end
        if full > registered:
            self._kv.cache_blocks(
                request.request_id,
                request.tokens_between(registered * size, full * size + lookahead),
            )
