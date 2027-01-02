"""Step composition strategies for :class:`~ayaka.scheduler.scheduler.Scheduler`.

A :class:`StepComposer` decides which requests enter the next step and whether that step
is ``PREFILL``, ``DECODE``, ``VERIFY``, or ``MIXED``.

- :class:`StrictSplitComposer`: the default strategy; a step is either prefill or decode,
  never mixed, enforcing ``max_consecutive_prefills`` so decode is never starved.
- :class:`MixedBudgetComposer`: opt-in server strategy that computes prompts in the steps
  that decode, and keeps the time between tokens of requests with a target under it by
  choosing what goes along from measured step costs.
"""

from __future__ import annotations

import logging
import math
from abc import ABCMeta
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final, Protocol, runtime_checkable

from ayaka.core.types import ForwardMode
from ayaka.kvcache.pressure import PressureLevel, PressureThresholds, evaluate_pressure
from ayaka.scheduler.planning import (
    grant_chunk,
    grant_rows,
    next_chunk,
    select_next_waiting,
    waits_for_inflight_prefix,
    waits_for_sibling,
)
from ayaka.scheduler.request import RequestStatus
from ayaka.scheduler.step_costs import DecodeWork, StepCosts
from ayaka.utils.validation import require_int, require_number

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping

    from ayaka.core.types import RequestId, TokenId
    from ayaka.kvcache.inflight import InFlightPrefixTracker
    from ayaka.kvcache.manager import KVCacheManager
    from ayaka.scheduler.queue import RequestQueue
    from ayaka.scheduler.request import Request
    from ayaka.scheduler.roster import Roster
    from ayaka.scheduler.step import StepInput

__all__ = [
    "ComposedStep",
    "MixedBudgetComposer",
    "MixedPace",
    "StepComposer",
    "StepStrategy",
    "StrictSplitComposer",
]

_LOG = logging.getLogger(__name__)

type _StepEntry = tuple[Request, int, tuple[TokenId, ...], bool]
#: Planned prompt chunks, and the longest time a request admitted for them had waited.
type _Chunks = tuple[list[_StepEntry], float]


@dataclass(frozen=True, slots=True)
class ComposedStep:
    """Result of one :meth:`StepComposer.compose` call."""

    mode: ForwardMode
    entries: tuple[_StepEntry, ...]
    prefill_count: int
    admit_delay: float = 0.0
    next_prefill_streak: int = 0


class StepComposer(metaclass=ABCMeta):  # noqa: B024 - concrete policy with virtual strategies
    """Try eligible mixed steps before applying the prefill fairness limit.

    A planner may return no step, for example when a prefill is waiting for
    cache space. Stop at the first usable plan because planning reserves rows.
    """

    @classmethod
    def __subclasshook__(cls, subclass: type[object], /) -> bool:
        # Keep the structural runtime check for user-defined planning strategies.
        if cls is StepComposer and issubclass(subclass, StepStrategy):
            return True
        return NotImplemented

    def __init__(self, max_consecutive_prefills: int) -> None:
        self._limit = max_consecutive_prefills

    def compose(
        self,
        *,
        decode_ready: bool,
        prefill_streak: int,
        lookahead: Mapping[RequestId, int],
        mixed: Callable[[], StepInput | None] | None,
        prefill: Callable[[], StepInput | None],
        decode: Callable[[Mapping[RequestId, int]], StepInput | None],
    ) -> StepInput | None:
        if decode_ready and mixed is not None:
            step = mixed()
            if step is not None:
                return step
        if decode_ready and prefill_streak >= self._limit:
            return decode(lookahead) or prefill()
        return prefill() or decode(lookahead)


@runtime_checkable
class StepStrategy(Protocol):
    """Strategy that composes the next batch of prefill/decode entries for a step."""

    def compose(
        self,
        *,
        roster: Roster,
        queue: RequestQueue,
        kv: KVCacheManager,
        inflight_prefixes: InFlightPrefixTracker,
        budget: int,
        max_running: int,
        max_model_len: int | None,
        lookahead: Mapping[RequestId, int],
        now: float,
        prefill_streak: int,
    ) -> ComposedStep | None:
        """Select requests and token counts for the next step, or ``None`` if none fit."""
        ...


def _can_mix(roster: Roster, kv: KVCacheManager) -> bool:
    """Whether decode rows may share a step with prefill chunks right now."""
    return kv.state_slots is None and not any(r.images for r in roster.running.values())


def _has_prefill_work(roster: Roster, queue: RequestQueue) -> bool:
    """Whether any text prefill work is running, resumable, or queued."""
    return (
        bool(roster.running_prefill)
        or any(not r.images for r in roster.preempted.values())
        or queue.peek() is not None
    )


def _plan_prefill_entries(
    *,
    roster: Roster,
    queue: RequestQueue,
    kv: KVCacheManager,
    inflight_prefixes: InFlightPrefixTracker,
    budget: int,
    max_running: int,
    now: float,
    pressure_thresholds: PressureThresholds,
    prefix_wait_timeout: float | None,
    allow_images: bool = True,
    whole_blocks: bool = True,
    cache_aware: bool = False,
    cache_aware_window: int = 16,
    cache_aware_max_passes: int = 8,
) -> _Chunks:
    """Allocate prefill chunks for in-progress, preempted, or newly admitted requests.

    Chunks end on block boundaries, which would halve a budget of less than two blocks; without
    ``whole_blocks`` they take all of it.
    """
    remaining = budget
    align = kv.block_size if whole_blocks else 1
    chunks: list[tuple[Request, int]] = []
    admit_delay = 0.0
    if roster.running_prefill:
        for request in roster.running_prefill.values():
            if remaining <= 0:
                break
            if request.inflight_rows > 0:
                continue
            if not allow_images and request.images:
                continue
            chunk = next_chunk(
                request.prefill_target,
                request.computed,
                remaining,
                align,
                request.image_spans,
            )
            size = grant_chunk(kv, request, chunk)
            if size:
                chunks.append((request, size))
                remaining -= size
    else:
        while roster.preempted and remaining > 0 and len(roster.running) < max_running:
            resuming = next(iter(roster.preempted.values()))
            if not allow_images and resuming.images:
                break
            tokens = resuming.prefill_tokens()
            if (
                roster.running
                and resuming.prefix_cache
                and not kv.prepare_disk_prefix(tokens, resuming.cache_salt)
            ):
                break
            match = (
                kv.match_and_promote_prefix(tokens, resuming.cache_salt)
                if resuming.prefix_cache
                else None
            )
            start = match.num_tokens if match is not None else 0
            size = grant_chunk(
                kv,
                resuming,
                next_chunk(
                    resuming.prefill_target,
                    start,
                    remaining,
                    align,
                    resuming.image_spans,
                ),
                match,
            )
            if not size:
                break
            roster.preempted.popitem(last=False)
            resuming.computed = start
            resuming.pending_state_restore = (
                match.checkpoint_digest if match is not None and match.num_tokens > 0 else None
            )
            if resuming.preempted_since is not None:
                resuming.preempted_seconds += max(0.0, now - resuming.preempted_since)
                resuming.preempted_since = None
            resuming.row = kv.table.row_of(resuming.request_id)
            resuming.move_to(RequestStatus.RUNNING)
            roster.mark_running(resuming)
            chunks.append((resuming, size))
            remaining -= size
        while not roster.preempted and remaining > 0 and len(roster.running) < max_running:
            if (
                roster.running
                and evaluate_pressure(kv.utilization, pressure_thresholds)
                is not PressureLevel.NORMAL
            ):
                break
            head, passed = select_next_waiting(
                queue=queue,
                roster=roster,
                kv=kv,
                cache_aware=cache_aware,
                allow_images=allow_images,
                window=cache_aware_window,
                max_passes=cache_aware_max_passes,
            )
            if (
                head is None
                or waits_for_sibling(roster, head)
                or (not allow_images and head.images)
            ):
                break
            if (
                roster.running
                and head.prefix_cache
                and not kv.prepare_disk_prefix(head.prompt, head.cache_salt)
            ):
                break
            match = (
                kv.match_and_promote_prefix(head.prompt, head.cache_salt)
                if head.prefix_cache
                else None
            )
            if waits_for_inflight_prefix(
                head,
                match,
                now,
                inflight_prefixes=inflight_prefixes,
                requests=roster.live,
                timeout=prefix_wait_timeout,
            ):
                break
            start = match.num_tokens if match is not None else 0
            size = grant_chunk(
                kv,
                head,
                next_chunk(head.prompt_length, start, remaining, align, head.image_spans),
                match,
            )
            if not size:
                break
            head.computed = head.cached_tokens = start
            head.pending_state_restore = (
                match.checkpoint_digest if match is not None and match.num_tokens > 0 else None
            )
            head.blocked_on = None
            admit_delay = max(admit_delay, now - head.arrival)
            if cache_aware:
                queue.remove(head.request_id)
            else:
                queue.pop()
            for earlier in passed:
                if not waits_for_sibling(roster, earlier):
                    earlier.passed_over += 1
            head.row = kv.table.row_of(head.request_id)
            head.move_to(RequestStatus.RUNNING)
            roster.mark_running(head)
            if match is not None and match.digests[match.num_blocks :]:
                inflight_prefixes.register(head.request_id, match.digests[match.num_blocks :])
            chunks.append((head, size))
            remaining -= size
    entries: list[_StepEntry] = [
        (
            r,
            size,
            r.tokens_between(r.computed, r.computed + size),
            r.computed + size >= r.prefill_target,
        )
        for r, size in chunks
    ]
    return entries, admit_delay


def _plan_decode_entries(
    *,
    roster: Roster,
    kv: KVCacheManager,
    max_model_len: int | None,
    lookahead: Mapping[RequestId, int],
    only: Collection[RequestId] | None = None,
) -> tuple[list[_StepEntry], ForwardMode]:
    """Allocate decode/verify rows for the ready requests, or for those of them in ``only``."""
    entries: list[_StepEntry] = []
    for request in roster.running_decode.values():
        if request.pending is None or (only is not None and request.request_id not in only):
            continue
        left = request.tokens_left(max_model_len)
        if request.inflight_rows > 0 and left <= request.inflight_rows:
            continue
        rows = grant_rows(
            kv,
            request,
            lookahead.get(request.request_id, 0),
            left,
            inflight_rows=request.inflight_rows,
        )
        if rows:
            entries.append((request, rows, (request.pending,), True))
    mode = ForwardMode.VERIFY if any(rows > 1 for _, rows, _, _ in entries) else ForwardMode.DECODE
    return entries, mode


class StrictSplitComposer:
    """Default scheduler strategy: separate prefill and decode, or mixed batches when enabled."""

    def __init__(
        self,
        *,
        max_consecutive_prefills: int = 2,
        pressure_thresholds: PressureThresholds | None = None,
        prefix_wait_timeout: float | None = 5.0,
        mixed_batches: bool = False,
        cache_aware: bool = False,
        cache_aware_window: int = 16,
        cache_aware_max_passes: int = 8,
    ) -> None:
        self._max_consecutive_prefills = require_int(
            max_consecutive_prefills, "max_consecutive_prefills", minimum=1
        )
        self._thresholds = pressure_thresholds or PressureThresholds()
        self._prefix_wait_timeout = prefix_wait_timeout
        self._mixed_batches = mixed_batches
        self._cache_aware = cache_aware
        self._cache_aware_window = cache_aware_window
        self._cache_aware_max_passes = cache_aware_max_passes

    @property
    def mixed_batches(self) -> bool:
        """Whether this composer pairs decode rows with prefill chunks when eligible."""
        return self._mixed_batches

    def compose(
        self,
        *,
        roster: Roster,
        queue: RequestQueue,
        kv: KVCacheManager,
        inflight_prefixes: InFlightPrefixTracker,
        budget: int,
        max_running: int,
        max_model_len: int | None,
        lookahead: Mapping[RequestId, int],
        now: float,
        prefill_streak: int,
    ) -> ComposedStep | None:
        ready = bool(roster.running_decode)
        if (
            self._mixed_batches
            and ready
            and _can_mix(roster, kv)
            and _has_prefill_work(roster, queue)
        ):
            decode_entries, decode_mode = _plan_decode_entries(
                roster=roster, kv=kv, max_model_len=max_model_len, lookahead={}
            )
            if decode_entries:
                remaining = budget - len(decode_entries)
                prefill_entries: list[_StepEntry] = []
                admit_delay = 0.0
                if remaining > 0:
                    prefill_entries, admit_delay = _plan_prefill_entries(
                        roster=roster,
                        queue=queue,
                        kv=kv,
                        inflight_prefixes=inflight_prefixes,
                        budget=remaining,
                        max_running=max_running,
                        now=now,
                        pressure_thresholds=self._thresholds,
                        prefix_wait_timeout=self._prefix_wait_timeout,
                        allow_images=False,
                        cache_aware=self._cache_aware,
                        cache_aware_window=self._cache_aware_window,
                        cache_aware_max_passes=self._cache_aware_max_passes,
                    )
                if prefill_entries:
                    return ComposedStep(
                        mode=ForwardMode.MIXED,
                        entries=(*prefill_entries, *decode_entries),
                        prefill_count=len(prefill_entries),
                        admit_delay=admit_delay,
                        next_prefill_streak=0,
                    )
                # Preserve decode KV reservations already granted by _plan_decode_entries.
                return ComposedStep(
                    mode=decode_mode,
                    entries=tuple(decode_entries),
                    prefill_count=0,
                    admit_delay=0.0,
                    next_prefill_streak=0,
                )
        if ready and prefill_streak >= self._max_consecutive_prefills:
            return self._try_decode(roster, kv, max_model_len, lookahead) or self._try_prefill(
                roster, queue, kv, inflight_prefixes, budget, max_running, now, prefill_streak
            )
        return self._try_prefill(
            roster, queue, kv, inflight_prefixes, budget, max_running, now, prefill_streak
        ) or self._try_decode(roster, kv, max_model_len, lookahead)

    def _try_prefill(
        self,
        roster: Roster,
        queue: RequestQueue,
        kv: KVCacheManager,
        inflight_prefixes: InFlightPrefixTracker,
        budget: int,
        max_running: int,
        now: float,
        prefill_streak: int,
    ) -> ComposedStep | None:
        entries, admit_delay = _plan_prefill_entries(
            roster=roster,
            queue=queue,
            kv=kv,
            inflight_prefixes=inflight_prefixes,
            budget=budget,
            max_running=max_running,
            now=now,
            pressure_thresholds=self._thresholds,
            prefix_wait_timeout=self._prefix_wait_timeout,
            cache_aware=self._cache_aware,
            cache_aware_window=self._cache_aware_window,
            cache_aware_max_passes=self._cache_aware_max_passes,
        )
        if not entries:
            return None
        return ComposedStep(
            mode=ForwardMode.PREFILL,
            entries=tuple(entries),
            prefill_count=len(entries),
            admit_delay=admit_delay,
            next_prefill_streak=prefill_streak + 1,
        )

    def _try_decode(
        self,
        roster: Roster,
        kv: KVCacheManager,
        max_model_len: int | None,
        lookahead: Mapping[RequestId, int],
    ) -> ComposedStep | None:
        entries, mode = _plan_decode_entries(
            roster=roster, kv=kv, max_model_len=max_model_len, lookahead=lookahead
        )
        if not entries:
            return None
        return ComposedStep(
            mode=mode,
            entries=tuple(entries),
            prefill_count=0,
            admit_delay=0.0,
            next_prefill_streak=0,
        )


@dataclass(frozen=True, slots=True)
class MixedPace:
    """How fast prompts are computed while requests with a target decode.

    Attributes:
        tokens: Prompt tokens that go along with a step.
        seconds: What such a step takes.
        steps: Steps until the last request with a target has reached its token limit.
        share: Share of the time lately in which there was such a request, which is what to
            expect after those steps.
    """

    tokens: int
    seconds: float
    steps: int
    share: float = 0.0


class MixedBudgetComposer:
    """Opt-in strategy that computes prompts in the steps that decode, at the pace targets allow.

    Without a target every step decodes all that is ready and fills the token budget with prompt
    chunks. A target, ``tpot_slo_ms`` for everybody or a request's own ``tbt_slo_ms``, limits what
    a step may take while a request it applies to is decoding. Then

    * the requests with a target decode in every step;
    * prompt tokens go along up to the largest step size that was measured to stay under the
      limit. Sizes are powers of two in rows, see :class:`~ayaka.scheduler.step_costs.StepCosts`.
      One size above is tried now and then, which is how the sizes get measured at all;
    * requests without a target decode when there is time left, the longest waiting first, because
      reading their KV takes time too. Every other step they come before the prompts.

    A limit below ``FLOOR`` times what the requests with a target take alone counts as that much:
    holding everything else back does not make the device faster. One step in ``PATIENCE`` may
    take longer than the limit. It goes to what was held back all that time, so that nothing waits
    for ever, or to trying a size again that used to be too slow.

    Steps with images or recurrent state cannot be shared. While there are such requests, prompts
    and decode take turns as in :class:`StrictSplitComposer`, and no limit is kept.

    Args:
        tpot_slo_ms: Most milliseconds of a step while anything decodes; ``None`` leaves it to the
            requests' own targets.
        costs: The measured step costs, shared with whoever measures them.
    """

    FLOOR: Final = 1.10
    PATIENCE: Final = 200
    #: Share of the limit that steps may use. Between two of them the engine also admits requests
    #: and hands tokens out, and that is part of the time between tokens too.
    AIM: Final = 0.97
    #: Prompt tokens of a step that goes to a prompt that was held back.
    OVERDUE_TOKENS: Final = 256
    #: Seconds over which :meth:`others_rate` looks back.
    RECENT: Final = 20.0

    def __init__(
        self,
        *,
        tpot_slo_ms: float | None = None,
        costs: StepCosts | None = None,
        max_consecutive_prefills: int = 2,
        pressure_thresholds: PressureThresholds | None = None,
        prefix_wait_timeout: float | None = 5.0,
        cache_aware: bool = False,
        cache_aware_window: int = 16,
        cache_aware_max_passes: int = 8,
    ) -> None:
        if tpot_slo_ms is not None:
            tpot_slo_ms = require_number(tpot_slo_ms, "tpot_slo_ms")
            if not 0.0 < tpot_slo_ms < math.inf:
                raise ValueError(f"tpot_slo_ms must be > 0, got {tpot_slo_ms}")
        self._tpot_slo_ms = tpot_slo_ms
        self._costs = StepCosts() if costs is None else costs
        self._max_consecutive_prefills = require_int(
            max_consecutive_prefills, "max_consecutive_prefills", minimum=1
        )
        self._thresholds = pressure_thresholds or PressureThresholds()
        self._prefix_wait_timeout = prefix_wait_timeout
        self._cache_aware = cache_aware
        self._cache_aware_window = cache_aware_window
        self._cache_aware_max_passes = cache_aware_max_passes
        self._held: dict[RequestId, int] = {}  # steps that ready requests were left out of
        self._prompts_held = 0
        self._within = 0  # limited steps since one that was allowed to take longer
        self._prompts_first = True
        self._decoded_alone = False
        self._warned = False
        self._others = _OthersRate(self.RECENT)
        self._pace: MixedPace | None = None
        self._last_limited: tuple[DecodeWork, float] | None = None

    @property
    def tpot_slo_ms(self) -> float | None:
        """Most milliseconds of a step while anything decodes, if the server sets one."""
        return self._tpot_slo_ms

    @property
    def costs(self) -> StepCosts:
        """The measured step costs that the sizes are chosen by."""
        return self._costs

    # -- the limit -------------------------------------------------------------------------

    def _limited(self, ready: Iterable[Request]) -> tuple[list[Request], float | None]:
        """The requests that a limit protects, and the limit in seconds if there is one."""
        if self._tpot_slo_ms is not None:
            limited = list(ready)
        else:
            limited = [request for request in ready if request.tbt_slo_ms is not None]
        targets = [r.tbt_slo_ms for r in limited if r.tbt_slo_ms is not None]
        if self._tpot_slo_ms is not None:
            targets.append(self._tpot_slo_ms)
        if not limited:
            return [], None
        limit = self.AIM * min(targets) / 1000.0
        alone = self._costs.decode_seconds(_decode_work(limited))
        if alone is not None and limit < self.FLOOR * alone:
            if limit < alone and not self._warned:
                self._warned = True
                _LOG.warning(
                    "a time between tokens of %.1f ms was asked for, but decoding alone takes "
                    "%.1f ms here; steps are limited to %.1f ms instead",
                    min(targets),
                    alone * 1000.0,
                    self.FLOOR * alone * 1000.0,
                )
            limit = self.FLOOR * alone
        return limited, limit

    def _largest(
        self, decode: DecodeWork, limit: float, budget: int, *, explore: bool = True
    ) -> int:
        """Rows of the largest step that decodes ``decode`` under ``limit`` with prompt tokens.

        0 if there is none. With ``explore``, a size is tried once all below it fit: twice at
        first, since the first step of a size may have to set up things that stay, and then when a
        step may take longer and it was not tried for ``PATIENCE`` steps.
        """
        best = 0
        size = 1 << decode.rows.bit_length()
        while size <= budget:
            tokens = size - decode.rows
            cost = self._costs.seconds(decode, prompt_tokens=tokens)
            if cost is None:
                return size if explore else best
            if cost > limit:
                new = self._costs.samples(decode, prompt_tokens=tokens) < 2
                stale = self._costs.age(decode, prompt_tokens=tokens) >= self.PATIENCE
                return size if explore and (new or (stale and self._may_exceed)) else best
            best = size
            size *= 2
        return best

    def _select(
        self,
        ready: list[Request],
        limited: list[Request],
        limit: float,
        *,
        prompts: bool,
        budget: int,
    ) -> tuple[set[RequestId], int]:
        """Who decodes in this step, and how many prompt tokens go along."""
        chosen = {request.request_id for request in limited}
        work = _decode_work(limited)
        self._within += 1
        self._prompts_held = self._prompts_held + 1 if prompts else 0
        prompts_overdue = self._may_exceed and self._prompts_held >= self.PATIENCE
        if self._costs.decode_seconds(work) is None:  # this step measures it
            return chosen, self.OVERDUE_TOKENS if prompts_overdue else 0
        others = sorted(
            (request for request in ready if request.request_id not in chosen),
            key=lambda request: -self._held.get(request.request_id, 0),
        )
        size = 0
        if prompts and (self._prompts_first or not others):
            size = self._largest(work, limit, budget)
        for request in others:
            more = work + _decode_work((request,))
            overdue = self._may_exceed and self._held.get(request.request_id, 0) >= self.PATIENCE
            if not overdue and not self._fits(more, size, limit):
                continue
            chosen.add(request.request_id)
            work = more
        if prompts and not size:
            size = self._largest(work, limit, budget)
        if prompts_overdue and not size:
            size = min(budget, self.OVERDUE_TOKENS + work.rows)
        self._held = {
            request.request_id: self._held.get(request.request_id, 0) + 1
            for request in others
            if request.request_id not in chosen
        }
        tokens = max(0, size - work.rows)
        if tokens:
            self._prompts_held = 0
        if self._may_exceed and not self._fits(work, size, limit):
            self._within = 0
        self._prompts_first = not self._prompts_first
        return chosen, tokens

    @property
    def _may_exceed(self) -> bool:
        return self._within >= self.PATIENCE

    def _fits(self, decode: DecodeWork, size: int, limit: float) -> bool:
        """Whether a step of ``size`` rows, or of decode alone if 0, is known to keep the limit."""
        if not size:
            seconds = self._costs.decode_seconds(decode)
        elif decode.rows < size:
            seconds = self._costs.seconds(decode, prompt_tokens=size - decode.rows)
        else:
            return False
        return seconds is not None and seconds <= limit

    def others_rate(self, running: int, *, context: int = 0) -> float | None:
        """Tokens a second that ``running`` requests without a target can expect together.

        ``None`` if no limit held such requests back lately. A request with more ``context`` than
        fits into a step under the last limit gets tokens only while there is none.
        """
        held = True
        if context and self._last_limited is not None:
            limited, limit = self._last_limited
            seconds = self._costs.decode_seconds(limited + DecodeWork(1, context))
            held = seconds is None or seconds <= limit
        return self._others.expect(running, held=held)

    def pace(self, roster: Roster, budget: int, max_model_len: int | None) -> MixedPace | None:
        """How prompts get on next to requests with a target, or ``None`` if there are none."""
        limited, limit = self._limited(
            [r for r in roster.running_decode.values() if r.pending is not None]
        )
        work = _decode_work(limited)
        alone = self._costs.decode_seconds(work)
        share = self._others.limited_share
        if limit is not None and alone is not None:
            size = self._largest(work, limit, budget, explore=False)
            tokens = max(0, size - work.rows)
            seconds = self._costs.seconds(work, prompt_tokens=tokens) if tokens else alone
            steps = max(request.tokens_left(max_model_len) for request in limited)
            self._pace = MixedPace(tokens, alone if seconds is None else seconds, steps, share)
            return self._pace
        if self._pace is None or share < 0.05:
            return None
        return replace(self._pace, steps=0, share=share)  # the next one will not be long

    # -- planning --------------------------------------------------------------------------

    def compose(
        self,
        *,
        roster: Roster,
        queue: RequestQueue,
        kv: KVCacheManager,
        inflight_prefixes: InFlightPrefixTracker,
        budget: int,
        max_running: int,
        max_model_len: int | None,
        lookahead: Mapping[RequestId, int],
        now: float,
        prefill_streak: int,
    ) -> ComposedStep | None:
        def prefill(tokens: int, *, whole_blocks: bool, images: bool = True) -> _Chunks:
            return _plan_prefill_entries(
                roster=roster,
                queue=queue,
                kv=kv,
                inflight_prefixes=inflight_prefixes,
                budget=tokens,
                max_running=max_running,
                now=now,
                pressure_thresholds=self._thresholds,
                prefix_wait_timeout=self._prefix_wait_timeout,
                allow_images=images,
                whole_blocks=whole_blocks,
                cache_aware=self._cache_aware,
                cache_aware_window=self._cache_aware_window,
                cache_aware_max_passes=self._cache_aware_max_passes,
            )

        ready = [r for r in roster.running_decode.values() if r.pending is not None]
        prompts = _has_prefill_work(roster, queue)
        mixes = (
            prompts and bool(ready) and _can_mix(roster, kv) and not _next_has_images(roster, queue)
        )
        turn = prompts and not mixes and prefill_streak < self._max_consecutive_prefills
        if not ready or turn:
            step = _prefill_step(prefill(budget, whole_blocks=True), prefill_streak)
            if step is not None or not ready:
                return step
        limited, limit = self._limited(ready)
        only: set[RequestId] | None = None
        tokens = budget if mixes else 0
        if limit is not None:
            only, tokens = self._select(ready, limited, limit, prompts=mixes, budget=budget)
            self._last_limited = _decode_work(limited), limit
        else:
            self._held.clear()
            self._prompts_held = 0
        if limit is None and mixes and not self._decoded_alone:
            tokens = 0  # one step alone, to tell later what of a shared one was decode
        decode_entries, decode_mode = _plan_decode_entries(
            roster=roster, kv=kv, max_model_len=max_model_len, lookahead=lookahead, only=only
        )
        if not decode_entries:
            return _prefill_step(prefill(budget, whole_blocks=True), prefill_streak)
        if self._tpot_slo_ms is None:
            others = sum(request.tbt_slo_ms is None for request, _, _, _ in decode_entries)
            self._others.step(now, others, ready=len(ready) - len(limited), limited=bool(limited))
        rows = sum(count for _, count, _, _ in decode_entries)
        tokens = min(tokens, budget - rows)
        chunks: _Chunks = ([], 0.0)
        if decode_mode is ForwardMode.DECODE and tokens > 0:
            chunks = prefill(tokens, whole_blocks=limit is None, images=False)
        prefill_entries, admit_delay = chunks
        self._decoded_alone |= not prefill_entries
        return ComposedStep(
            mode=ForwardMode.MIXED if prefill_entries else decode_mode,
            entries=(*prefill_entries, *decode_entries),
            prefill_count=len(prefill_entries),
            admit_delay=admit_delay,
            next_prefill_streak=0,
        )


class _OthersRate:
    """What requests without a target got lately, next to those that go first.

    Running means over about ``seconds``, by time and not by steps: what prefill takes is time in
    which nobody decodes.
    """

    def __init__(self, seconds: float) -> None:
        self._recent = seconds
        self._at: float | None = None
        self._last = (0, 0, False)  # rows decoded, requests ready, whether under a limit
        self._weight = 0.0
        self._limited = 0.0  # share of the time under a limit
        self._held = 0.0  # tokens a second from that time, over all time
        self._free = 0.0  # and from the rest
        self._ready = 0.0

    def step(self, now: float, rows: int, *, ready: int, limited: bool) -> None:
        """A step is planned at ``now``; the one before it ends here."""
        if self._at is not None and now > self._at:
            passed = now - self._at
            last_rows, last_ready, was_limited = self._last
            weight = -math.expm1(-min(passed, 1.0) / self._recent)  # longer: nothing was running
            self._weight += weight * (1.0 - self._weight)
            rate = last_rows / passed
            self._limited += weight * (was_limited - self._limited)
            self._held += weight * (rate * was_limited - self._held)
            self._free += weight * (rate * (not was_limited) - self._free)
            self._ready += weight * (last_ready - self._ready)
        self._at = now
        self._last = (rows, ready, limited)

    @property
    def limited_share(self) -> float:
        """Share of the time lately that was under a limit."""
        return self._limited / self._weight if self._weight else 0.0

    def expect(self, running: int, *, held: bool = True) -> float | None:
        """Tokens a second for ``running`` requests; ``None`` without a limit lately.

        Without ``held`` only those from the time in which there is no limit.
        """
        if self.limited_share < 0.05:
            return None
        # Under a limit more requests share the same few rows. Otherwise each brings its own.
        scale = running * self._weight / max(self._ready, self._weight)
        return max((self._held * held + self._free * scale) / self._weight, 0.1)


def _decode_work(requests: Iterable[Request]) -> DecodeWork:
    """One row each, which reads the KV of its request and its own."""
    contexts = [request.computed + 1 for request in requests]
    return DecodeWork(len(contexts), sum(contexts))


def _next_has_images(roster: Roster, queue: RequestQueue) -> bool:
    """Whether the prompt that is next in line has images, which no shared step can hold."""
    if roster.running_prefill:
        return False
    head = next(iter(roster.preempted.values()), None) or queue.peek()
    return head is not None and bool(head.images)


def _prefill_step(chunks: _Chunks, prefill_streak: int) -> ComposedStep | None:
    entries, admit_delay = chunks
    if not entries:
        return None
    return ComposedStep(
        mode=ForwardMode.PREFILL,
        entries=tuple(entries),
        prefill_count=len(entries),
        admit_delay=admit_delay,
        next_prefill_streak=prefill_streak + 1,
    )
