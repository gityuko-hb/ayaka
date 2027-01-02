"""Step composition strategies for :class:`~ayaka.scheduler.scheduler.Scheduler`.

A :class:`StepComposer` decides which requests enter the next step and whether that step
is ``PREFILL``, ``DECODE``, ``VERIFY``, or ``MIXED``.

- :class:`StrictSplitComposer`: the default strategy; a step is either prefill or decode,
  never mixed, enforcing ``max_consecutive_prefills`` so decode is never starved.
- :class:`MixedBudgetComposer`: opt-in server strategy that schedules decode requests
  first to lock inter-token latency (ITL) under a target TPOT SLO, then fills the
  remaining time and token budget with chunked prefill using an EWMA latency estimator.
"""

from __future__ import annotations

import math
from abc import ABCMeta
from dataclasses import dataclass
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
from ayaka.utils.validation import require_int, require_number

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from ayaka.core.types import RequestId, TokenId
    from ayaka.kvcache.inflight import InFlightPrefixTracker
    from ayaka.kvcache.manager import KVCacheManager
    from ayaka.scheduler.queue import RequestQueue
    from ayaka.scheduler.request import Request
    from ayaka.scheduler.roster import Roster
    from ayaka.scheduler.step import StepInput

__all__ = [
    "DEFAULT_TPOT_SLO_MS",
    "ComposedStep",
    "MixedBudgetComposer",
    "StepComposer",
    "StepStrategy",
    "StrictSplitComposer",
]

#: Default per-step decode latency target (ms) when ``step_composer="mixed_budget"`` omits one.
DEFAULT_TPOT_SLO_MS: Final[float] = 50.0

type _StepEntry = tuple[Request, int, tuple[TokenId, ...], bool]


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
    cache_aware: bool = False,
    cache_aware_window: int = 16,
    cache_aware_max_passes: int = 8,
) -> tuple[list[_StepEntry], float]:
    """Allocate prefill chunks for in-progress, preempted, or newly admitted requests."""
    remaining = budget
    chunks: list[tuple[Request, int]] = []
    admit_delay = 0.0
    if roster.running_prefill:
        block_size = kv.block_size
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
                block_size,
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
                    kv.block_size,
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
                next_chunk(head.prompt_length, start, remaining, kv.block_size, head.image_spans),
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
) -> tuple[list[_StepEntry], ForwardMode]:
    """Allocate decode/verify rows for every ready request in ``roster.running_decode``."""
    entries: list[_StepEntry] = []
    for request in roster.running_decode.values():
        if request.pending is None:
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


class MixedBudgetComposer:
    """Opt-in TPOT-SLO-aware mixed prefill+decode composer with EWMA latency estimation.

    Always reserves decode rows first to protect inter-token latency, then allocates
    ``chunk_budget = clamp(floor((tpot_slo_ms - t_decode(B)) / c_p), 0, budget - B_rows)``
    prefill tokens into a ``ForwardMode.MIXED`` step (prefill entries first, decode entries
    second). Falls back to pure ``DECODE``/``VERIFY`` when no prefill headroom or demand
    exists, or pure ``PREFILL`` when no request is decoding.
    """

    def __init__(
        self,
        *,
        tpot_slo_ms: float = DEFAULT_TPOT_SLO_MS,
        ewma_alpha: float = 0.2,
        base_decode_ms: float = 5.0,
        decode_per_req_ms: float = 0.25,
        decode_per_block_ms: float = 0.0,
        prefill_ms_per_token: float = 0.05,
        pressure_thresholds: PressureThresholds | None = None,
        prefix_wait_timeout: float | None = 5.0,
        cache_aware: bool = False,
        cache_aware_window: int = 16,
        cache_aware_max_passes: int = 8,
    ) -> None:
        slo = require_number(tpot_slo_ms, "tpot_slo_ms")
        alpha = require_number(ewma_alpha, "ewma_alpha")
        base = require_number(base_decode_ms, "base_decode_ms")
        per_req = require_number(decode_per_req_ms, "decode_per_req_ms")
        per_block = require_number(decode_per_block_ms, "decode_per_block_ms")
        c_p = require_number(prefill_ms_per_token, "prefill_ms_per_token")
        if not 0.0 < slo < math.inf:
            raise ValueError(f"tpot_slo_ms must be > 0, got {slo}")
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"ewma_alpha must be in (0, 1], got {alpha}")
        if (
            not math.isfinite(base)
            or not math.isfinite(per_req)
            or not math.isfinite(per_block)
            or base < 0.0
            or per_req < 0.0
            or per_block < 0.0
        ):
            raise ValueError("decode latency parameters must be finite and >= 0")
        if not 0.0 < c_p < math.inf:
            raise ValueError(f"prefill_ms_per_token must be > 0, got {c_p}")
        self._tpot_slo_ms = float(slo)
        self._ewma_alpha = float(alpha)
        self._base_decode_ms = float(base)
        self._decode_per_req_ms = float(per_req)
        self._decode_per_block_ms = float(per_block)
        self._prefill_ms_per_token = float(c_p)
        self._thresholds = pressure_thresholds or PressureThresholds()
        self._prefix_wait_timeout = prefix_wait_timeout
        self._cache_aware = cache_aware
        self._cache_aware_window = cache_aware_window
        self._cache_aware_max_passes = cache_aware_max_passes

    @property
    def tpot_slo_ms(self) -> float:
        """Target per-step decode latency ceiling in milliseconds."""
        return self._tpot_slo_ms

    @property
    def prefill_ms_per_token(self) -> float:
        """Current EWMA estimate of marginal prefill cost per token in milliseconds."""
        return self._prefill_ms_per_token

    def estimate_decode_ms(self, decode_batch: int, *, kv_blocks: int = 0) -> float:
        """Estimated decode latency ``t_decode(B, K_blk)`` in milliseconds."""
        if decode_batch <= 0:
            return 0.0
        return (
            self._base_decode_ms
            + self._decode_per_req_ms * decode_batch
            + self._decode_per_block_ms * max(0, kv_blocks)
        )

    def prefill_chunk_budget(
        self,
        *,
        decode_batch: int,
        decode_rows: int,
        total_budget: int,
        slo_ms: float | None = None,
        kv_blocks: int = 0,
    ) -> int:
        """Compute ``clamp(floor((slo_ms - t_decode(B, K_blk)) / c_p), 0, budget - B_rows)``."""
        token_cap = max(0, total_budget - decode_rows)
        if token_cap == 0:
            return 0
        target_ms = self._tpot_slo_ms if slo_ms is None else slo_ms
        headroom_ms = target_ms - self.estimate_decode_ms(decode_batch, kv_blocks=kv_blocks)
        if headroom_ms <= 0.0:
            return 0
        slo_tokens = math.floor(headroom_ms / self._prefill_ms_per_token)
        return max(0, min(slo_tokens, token_cap))

    def observe(
        self,
        *,
        decode_batch: int,
        prefill_tokens: int,
        step_ms: float,
        kv_blocks: int = 0,
    ) -> None:
        """Update the TPOT EWMA latency estimates from an observed step duration."""
        measured = require_number(step_ms, "step_ms")
        if not 0.0 <= measured < math.inf:
            raise ValueError(f"step_ms must be finite and >= 0, got {measured}")
        alpha = self._ewma_alpha
        if decode_batch > 0 and prefill_tokens == 0:
            predicted = self.estimate_decode_ms(decode_batch, kv_blocks=kv_blocks)
            error = measured - predicted
            self._base_decode_ms = max(0.0, self._base_decode_ms + alpha * error)
        elif prefill_tokens > 0:
            decode_part = self.estimate_decode_ms(decode_batch, kv_blocks=kv_blocks)
            marginal = max(1e-4, (measured - decode_part) / prefill_tokens)
            self._prefill_ms_per_token = (
                1.0 - alpha
            ) * self._prefill_ms_per_token + alpha * marginal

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
        decode_entries, decode_mode = _plan_decode_entries(
            roster=roster, kv=kv, max_model_len=max_model_len, lookahead=lookahead
        )
        if decode_entries:
            decode_rows = sum(rows for _, rows, _, _ in decode_entries)
            tbt_targets = [
                req.tbt_slo_ms for req, _, _, _ in decode_entries if req.tbt_slo_ms is not None
            ]
            effective_slo_ms = (
                min(self._tpot_slo_ms, *tbt_targets) if tbt_targets else self._tpot_slo_ms
            )
            kv_blocks = (
                sum(len(kv.blocks(req.request_id)[0]) for req, _, _, _ in decode_entries)
                if self._decode_per_block_ms > 0.0
                else 0
            )
            chunk_budget = self.prefill_chunk_budget(
                decode_batch=len(decode_entries),
                decode_rows=decode_rows,
                total_budget=budget,
                slo_ms=effective_slo_ms,
                kv_blocks=kv_blocks,
            )
            prefill_entries: list[_StepEntry] = []
            admit_delay = 0.0
            if decode_mode is ForwardMode.DECODE and chunk_budget > 0 and _can_mix(roster, kv):
                prefill_entries, admit_delay = _plan_prefill_entries(
                    roster=roster,
                    queue=queue,
                    kv=kv,
                    inflight_prefixes=inflight_prefixes,
                    budget=chunk_budget,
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
            return ComposedStep(
                mode=decode_mode,
                entries=tuple(decode_entries),
                prefill_count=0,
                admit_delay=0.0,
                next_prefill_streak=0,
            )
        prefill_entries, admit_delay = _plan_prefill_entries(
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
        if not prefill_entries:
            return None
        return ComposedStep(
            mode=ForwardMode.PREFILL,
            entries=tuple(prefill_entries),
            prefill_count=len(prefill_entries),
            admit_delay=admit_delay,
            next_prefill_streak=prefill_streak + 1,
        )
