"""What the engine measured about its own speed, and which requests it refuses because of it.

:class:`OnlineLatencyModel` holds running estimates of the step costs, fed by the engine with the
steps it ran. Nothing is profiled ahead: until the first step of a kind was measured its estimate
is ``None``, and callers keep the behavior they have without one.

:class:`PrefillBacklog` counts the prompt tokens that are still to be computed, request by request,
so both schedulers can say what stands between a new request and its first token without walking
their queues. :class:`SloAdmissionPolicy` turns that :class:`Load` into a predicted time to the
first token and refuses the request when its target cannot be met *because of the work ahead of
it*. A request that is late only because its own prompt is long is admitted: waiting and asking
again would not make it faster.

Importing this module never loads torch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from ayaka.core.errors import OverloadedError
from ayaka.utils.validation import require_number

if TYPE_CHECKING:
    from collections.abc import Callable

    from ayaka.configs.scheduler import SchedulerConfig
    from ayaka.core.types import RequestId
    from ayaka.scheduler.composer import MixedPace

__all__ = [
    "AdmissionGate",
    "Load",
    "OnlineLatencyModel",
    "PrefillBacklog",
    "PrefillWork",
    "SloAdmissionDecision",
    "SloAdmissionPolicy",
    "compute_deadline_mlu",
    "ends_needed",
]

#: A prefill of fewer tokens says more about the fixed cost of a step than about its speed.
_MIN_PREFILL_TOKENS: Final = 64

#: How much the mean depths of the measured prefills must differ before a cost that grows with
#: depth is told apart from one that does not (their variance over their mean square).
_MIN_DEPTH_SPREAD: Final = 0.05

#: Share of its target a background request may be predicted to use before it is refused.
_BACKGROUND_MARGIN: Final = 0.85

#: The longest a refused client is told to wait, in seconds.
_MAX_RETRY_AFTER: Final = 30


@dataclass(frozen=True, slots=True)
class PrefillWork:
    """Prompt tokens to compute, and how deep in their prompts they lie.

    A token attends to everything before it, so it costs more the deeper it is. Both numbers add
    up over chunks and requests.

    Attributes:
        tokens: How many tokens.
        squares: ``stop² - start²`` summed over the spans: twice the sum of their positions.
    """

    tokens: int = 0
    squares: int = 0

    @classmethod
    def between(cls, start: int, stop: int) -> PrefillWork:
        """The tokens ``start .. stop`` of one prompt."""
        return cls(stop - start, stop * stop - start * start)

    def __add__(self, other: PrefillWork) -> PrefillWork:
        return PrefillWork(self.tokens + other.tokens, self.squares + other.squares)

    def __sub__(self, other: PrefillWork) -> PrefillWork:
        return PrefillWork(self.tokens - other.tokens, self.squares - other.squares)


class OnlineLatencyModel:
    """Running estimates of the prefill time per token, of a decode step and of a whole request.

    The prefill time is ``a * tokens + b * squares``, fitted by least squares over moving averages.
    Samples weigh by their tokens, so the short remainder of a cached prompt, whose time is mostly
    the step's fixed cost, hardly counts. While all prompts are about equally long the second term
    cannot be told from the first and stays out.

    Args:
        alpha: Weight of the newest sample, in ``(0, 1]``.
    """

    def __init__(self, *, alpha: float = 0.15) -> None:
        weight = require_number(alpha, "alpha")
        if not 0.0 < weight <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self._alpha = weight
        # Averages of n, s, s²/n, y and s*y/n for samples of n tokens, s squares and y seconds.
        self._sums = (0.0, 0.0, 0.0, 0.0, 0.0)
        self._fit = (0.0, 0.0)
        self._decode_seconds: float | None = None
        self._samples = 0
        self._service_seconds: float | None = None
        self._output_share: float | None = None

    @property
    def prefill_samples(self) -> int:
        """Prefill measurements taken so far."""
        return self._samples

    @property
    def prefill_seconds_per_token(self) -> float | None:
        """Mean seconds per token of what was measured, or ``None`` before the first."""
        return self._sums[3] / self._sums[0] if self._samples else None

    @property
    def decode_step_seconds(self) -> float | None:
        """Estimated seconds of one decode step, or ``None`` before the first measurement."""
        return self._decode_seconds

    @property
    def service_seconds(self) -> float | None:
        """Estimated seconds from a request's first chunk to its end, or ``None`` before one."""
        return self._service_seconds

    @property
    def output_share(self) -> float | None:
        """Share of their ``max_tokens`` that requests use, or ``None`` before one ended."""
        return self._output_share

    def prefill_seconds(self, work: PrefillWork) -> float | None:
        """Estimated seconds to prefill ``work``, or ``None`` before a measurement."""
        if not self._samples:
            return None
        per_token, per_square = self._fit
        return per_token * work.tokens + per_square * work.squares

    def observe_prefill(self, work: PrefillWork, seconds: float) -> bool:
        """Record that prefilling ``work`` took ``seconds`` on a device that was waited for.

        Returns:
            Whether it counted. Samples too short to tell a rate from are ignored.
        """
        if work.tokens < _MIN_PREFILL_TOKENS or not (0.0 < seconds < math.inf):
            return False
        n, s = float(work.tokens), float(work.squares)
        weight = self._alpha if self._samples else 1.0
        sample = (n, s, s * s / n, seconds, s * seconds / n)
        self._sums = tuple(  # type: ignore[assignment]  # five in, five out
            old + weight * (new - old) for old, new in zip(self._sums, sample, strict=True)
        )
        self._samples += 1
        self._fit = self._solve()
        return True

    def _solve(self) -> tuple[float, float]:
        n, s, ss, y, sy = self._sums
        flat = (y / n, 0.0)
        spread = n * ss - s * s
        if spread <= _MIN_DEPTH_SPREAD * n * ss:
            return flat
        per_square = (n * sy - s * y) / spread
        per_token = (y - per_square * s) / n
        if per_square <= 0.0:
            return flat
        return (per_token, per_square) if per_token > 0.0 else (0.0, sy / ss)

    def observe_decode(self, seconds: float) -> None:
        """Record the time of one decode step."""
        if not (0.0 < seconds < math.inf):
            return
        self._decode_seconds = self._average(self._decode_seconds, seconds)

    def observe_service(self, seconds: float) -> None:
        """Record how long a request that ended had run."""
        if not (0.0 <= seconds < math.inf):
            return
        self._service_seconds = self._average(self._service_seconds, seconds)

    def observe_output(self, tokens: int, max_tokens: int) -> None:
        """Record how many of the tokens it might have had a request took to its end."""
        if max_tokens > 0:
            self._output_share = self._average(self._output_share, min(1.0, tokens / max_tokens))

    def _average(self, previous: float | None, sample: float) -> float:
        return sample if previous is None else previous + self._alpha * (sample - previous)


@dataclass(slots=True)
class _Pending:
    priority: int
    work: PrefillWork
    waiting: bool = True


@dataclass(slots=True)
class _Lane:
    work: PrefillWork = field(default_factory=PrefillWork)
    requests: int = 0


class PrefillBacklog:
    """Prompt tokens still to be computed, by request, with running totals.

    A request is *waiting* until its first chunk is planned and *started* from then on, also while
    it is preempted: what was admitted before goes ahead of anything in the queue.
    """

    def __init__(self) -> None:
        self._requests: dict[RequestId, _Pending] = {}
        self._started = PrefillWork()
        self._waiting: dict[int, _Lane] = {}  # by priority

    def __len__(self) -> int:
        return len(self._requests)

    @property
    def started(self) -> PrefillWork:
        """What is left of the prompts whose prefill has begun."""
        return self._started

    def waiting(self, *, min_priority: int | None = None) -> tuple[PrefillWork, int]:
        """The prompts in the queue and how many there are, from ``min_priority`` up if given."""
        work, requests = PrefillWork(), 0
        for priority, lane in self._waiting.items():
            if min_priority is None or priority >= min_priority:
                work += lane.work
                requests += lane.requests
        return work, requests

    def add(self, request_id: RequestId, *, priority: int, work: PrefillWork) -> None:
        """Count a request that joined the queue with ``work`` to compute."""
        self.drop(request_id)
        self._requests[request_id] = _Pending(priority, work)
        lane = self._waiting.setdefault(priority, _Lane())
        lane.work += work
        lane.requests += 1

    def start(self, request_id: RequestId, *, left: PrefillWork) -> None:
        """A prefill chunk of the request was planned, or it was preempted: ``left`` remains.

        ``left`` replaces what was counted before, so a prefix that was cached or evicted while
        the request waited corrects itself here.
        """
        self.drop(request_id)
        if left.tokens > 0:
            self._requests[request_id] = _Pending(0, left, waiting=False)
            self._started += left

    def drop(self, request_id: RequestId) -> None:
        """Forget a request that ended; one that is not counted is ignored."""
        entry = self._requests.pop(request_id, None)
        if entry is None:
            return
        if not entry.waiting:
            self._started -= entry.work
            return
        lane = self._waiting[entry.priority]
        lane.work -= entry.work
        lane.requests -= 1
        if lane.requests == 0:
            del self._waiting[entry.priority]


@dataclass(frozen=True, slots=True)
class Load:
    """What a new request finds in front of it.

    Attributes:
        own: The part of its prompt that no cache holds.
        started: What is left of prompts whose prefill has begun.
        waiting: The prompts queued ahead of it.
        behind: The prompts queued that it goes ahead of.
        waiting_requests: Requests queued ahead of it.
        running: Requests that hold KV.
        decoding: Whether any of them is decoding, so decode steps come between prefill steps.
        ends_needed: How many running requests must end before it gets a place and KV.
        kv_utilization: Share of the KV that requests hold, in ``[0, 1]``.
        waited: Seconds since its caller sent it: the engine takes requests between two steps.
        time_left: Seconds until its own time limit, if it has one.
        output_seconds: Seconds its output is expected to take next to requests that go first;
            ``None`` if nobody goes first.
        others_late: Seconds by which it would make one of the requests that were admitted
            before run out of time.
    """

    own: PrefillWork
    started: PrefillWork = field(default_factory=PrefillWork)
    waiting: PrefillWork = field(default_factory=PrefillWork)
    behind: PrefillWork = field(default_factory=PrefillWork)
    waiting_requests: int = 0
    running: int = 0
    decoding: bool = False
    ends_needed: int = 0
    kv_utilization: float = 0.0
    waited: float = 0.0
    time_left: float | None = None
    output_seconds: float | None = None
    others_late: float = 0.0


def compute_deadline_mlu(predicted_seconds: float, target_seconds: float) -> float:
    """How much of a target a prediction uses up: above 1 it is missed."""
    return predicted_seconds / target_seconds


def ends_needed(
    *,
    running: int,
    ahead: int,
    max_running: int,
    waiting_tokens: int,
    utilization: float,
    pressure_high: float,
    pool_tokens: int,
) -> int:
    """How many running requests must end before a new one gets a place and KV.

    Places are counted exactly. KV is estimated: admission pauses while requests hold
    ``pressure_high`` of the pool, and the prompts ahead take their share first; each end is
    taken to free what a running request holds on average.
    """
    if running == 0:
        return 0
    places = max(0, running + ahead + 1 - max_running)
    shortage = (utilization - pressure_high) * pool_tokens + waiting_tokens
    if shortage < 0:
        return places
    held = max(1.0, utilization * pool_tokens / running)
    kv_ends = min(running + ahead, 1 + math.floor(shortage / held))
    return max(places, kv_ends)


@dataclass(frozen=True, slots=True)
class SloAdmissionDecision:
    """Whether a request is admitted, and the numbers behind it.

    Attributes:
        reason: Why it was refused, or ``None`` if it was admitted.
        predicted_ttft_ms: Predicted milliseconds to its first token; ``None`` if not predicted.
        slo_ttft_ms: The target it was held against, if any.
        mlu: The prediction as a share of the target, if there are both.
        retry_after_s: Seconds after which asking again is worth it, for a refused request.
    """

    reason: str | None = None
    predicted_ttft_ms: float | None = None
    slo_ttft_ms: float | None = None
    mlu: float | None = None
    retry_after_s: int = 1

    @property
    def admitted(self) -> bool:
        """Whether the request goes into the queue."""
        return self.reason is None

    def error(self) -> OverloadedError:
        """The error a refused request is answered with."""
        if self.reason == "kv_pressure":
            message = "the KV cache is under pressure and background requests have to wait"
        elif self.reason == "predicted_timeout":
            message = "the request is predicted to reach its time limit before its output is done"
        else:
            message = (
                f"the first token is predicted after {self.predicted_ttft_ms:.0f} ms, "
                f"with a target of {self.slo_ttft_ms:.0f} ms"
            )
        context: dict[str, object] = {"reason": self.reason, "retry_after_s": self.retry_after_s}
        if self.predicted_ttft_ms is not None:
            context["predicted_ttft_ms"] = round(self.predicted_ttft_ms, 1)
        if self.slo_ttft_ms is not None:
            context["slo_ttft_ms"] = self.slo_ttft_ms
        if self.mlu is not None:
            context["mlu"] = round(self.mlu, 3)
        return OverloadedError(f"{message}; retry in {self.retry_after_s} s", context=context)


class SloAdmissionPolicy:
    """Refuses requests whose first token would be late because of the work ahead of them.

    Two lanes, interactive and background, keep their own state. A lane starts to refuse when a
    request is predicted to use more than ``slo_reject_margin`` of its target and stops once one
    would use less than ``slo_admit_margin``, so the answer does not flip with every request.
    Only requests held against the server's own target move that state: a client that asks for
    a first token in one millisecond is refused alone.

    Args:
        config: The margins, the default target and the background threshold.
        latency: The measured costs.
        token_budget: Most tokens of one prefill step.
        mixed_pace: How prompts get on while requests with a target between tokens decode, or
            ``None`` from it while there is no such request.
    """

    def __init__(
        self,
        config: SchedulerConfig,
        latency: OnlineLatencyModel,
        *,
        token_budget: int,
        mixed_pace: Callable[[], MixedPace | None] = lambda: None,
    ) -> None:
        self._config = config
        self._latency = latency
        self._token_budget = token_budget
        self._mixed_pace = mixed_pace
        self._refusing = {False: False, True: False}  # background? -> refusing now

    def predict(self, load: Load) -> tuple[float, float] | None:
        """``(seconds to the first token, the part still to wait for others)``, if measured.

        The first counts from when the caller sent the request. Prefill runs the prompts ahead
        and then this one, with a decode step after every ``max_consecutive_prefills`` of them
        while requests decode. ``mixed_budget`` decodes in every one of them, and computes few
        prompt tokens at a time until the last request with a target between tokens is done. A
        request that needs others to end first waits for that instead when it takes longer: both
        go on at the same time.
        With ``n`` requests running, one of them ends every ``n``-th part of the time a request
        runs.

        A step answers all its requests at its end, and the last step of this prompt is filled up
        with the prompts behind it. Their share delays the first token but is nobody's to wait
        for, so it counts as the request's own.
        """
        latency = self._latency
        ahead = latency.prefill_seconds(load.started + load.waiting)
        own = latency.prefill_seconds(load.own)
        if ahead is None or own is None:
            return None
        budget = self._token_budget
        mixed = self._config.step_composer == "mixed_budget"
        # Prompts already begun are finished first, in steps that take in no new request.
        begun = math.ceil(load.started.tokens / budget)
        before = math.ceil(load.waiting.tokens / budget)
        until = math.ceil((load.waiting.tokens + load.own.tokens) / budget)
        if load.behind.tokens:
            spare = until * budget - load.waiting.tokens - load.own.tokens
            share = min(1.0, spare / load.behind.tokens)
            own += share * (latency.prefill_seconds(load.behind) or 0.0)
        if load.decoding:
            step = latency.decode_step_seconds or 0.0
            if mixed:
                ahead += (begun + before) * step
                own += (until - before) * step
            elif not self._config.mixed_batches:
                every = self._config.max_consecutive_prefills
                decodes_ahead = (begun + before) // every
                ahead += decodes_ahead * step
                own += ((begun + until) // every - decodes_ahead) * step
        held_up = 0.0
        pace = self._mixed_pace() if mixed else None
        tokens = load.started.tokens + load.waiting.tokens + load.own.tokens
        if pace is not None and tokens and ahead + own > 0.0:
            # Until the last request with a target is done, prompts advance at its pace, and
            # afterwards at that pace for the share of the time in which there is another one.
            left = tokens - pace.steps * pace.tokens
            if left <= 0:
                needed = tokens / pace.tokens * pace.seconds
            else:
                share = min(pace.share, 0.95)
                speed = share * pace.tokens / pace.seconds + (1.0 - share) * tokens / (ahead + own)
                needed = pace.steps * pace.seconds + left / speed
            held_up = needed - (ahead + own)
        wait = max(ahead + max(0.0, held_up), load.ends_needed * self._seconds_per_end(load))
        return load.waited + wait + own, wait

    def _seconds_per_end(self, load: Load) -> float:
        return (self._latency.service_seconds or 0.0) / max(1, load.running)

    def evaluate(
        self, load: Load, *, priority: int, ttft_slo_ms: float | None
    ) -> SloAdmissionDecision:
        """Decide about a request; ``ttft_slo_ms`` is its own target, if it brought one."""
        config = self._config
        background = priority < config.background_priority_threshold
        if not (load.running or load.waiting_requests or load.started.tokens):
            self._refusing[background] = False
            return SloAdmissionDecision()
        if background and load.kv_utilization >= config.pressure_high:
            return SloAdmissionDecision(
                reason="kv_pressure", retry_after_s=_whole_seconds(self._seconds_per_end(load))
            )
        target_ms = config.default_ttft_slo_ms if ttft_slo_ms is None else ttft_slo_ms
        prediction = self.predict(load)
        warm = self._latency.prefill_samples >= config.slo_warmup_steps
        if warm and prediction is not None and load.output_seconds is not None:
            # To begin and then run out of time would cost everybody else, and give it nothing.
            late_by = load.others_late
            if load.time_left is not None:
                finish = prediction[0] - load.waited + load.output_seconds
                late_by = max(late_by, finish - load.time_left)
            if late_by > 0.0:
                return SloAdmissionDecision(
                    reason="predicted_timeout",
                    predicted_ttft_ms=prediction[0] * 1000.0,
                    slo_ttft_ms=target_ms,
                    retry_after_s=_whole_seconds(late_by),
                )
        if target_ms is None or prediction is None:
            return SloAdmissionDecision(slo_ttft_ms=target_ms)
        predicted, wait = prediction
        target = target_ms / 1000.0
        mlu = compute_deadline_mlu(predicted, target)
        refuse_above = config.slo_reject_margin
        admit_below = config.slo_admit_margin
        if background and refuse_above > _BACKGROUND_MARGIN:
            admit_below *= _BACKGROUND_MARGIN / refuse_above
            refuse_above = _BACKGROUND_MARGIN
        limit = admit_below if self._refusing[background] else refuse_above
        late = mlu > limit and wait > 0.0 and warm
        if ttft_slo_ms is None:
            self._refusing[background] = late
        if not late:
            return SloAdmissionDecision(
                predicted_ttft_ms=predicted * 1000.0, slo_ttft_ms=target_ms, mlu=mlu
            )
        return SloAdmissionDecision(
            reason="predicted_ttft_slo_exceeded",
            predicted_ttft_ms=predicted * 1000.0,
            slo_ttft_ms=target_ms,
            mlu=mlu,
            # Until the prediction is back under the limit, or nothing is ahead any more.
            retry_after_s=_whole_seconds(min(wait, predicted - admit_below * target)),
        )


class AdmissionGate:
    """The backlog and the policy of one scheduler, and the order they are used in.

    Both schedulers call :meth:`admit` after their own checks and before they keep anything, so a
    refused request leaves no trace and both give the same answer to the same load.
    """

    def __init__(
        self,
        config: SchedulerConfig,
        latency: OnlineLatencyModel,
        *,
        token_budget: int,
        max_running: int,
        block_size: int,
        clock: Callable[[], float],
        mixed_pace: Callable[[], MixedPace | None] = lambda: None,
    ) -> None:
        self.backlog = PrefillBacklog()
        self._latency = latency
        self._clock = clock
        self._since: dict[RequestId, float] = {}  # when the first chunk of each was planned
        self._skip_service: set[RequestId] = set()  # internal requests (e.g. prewarm)
        self.policy = SloAdmissionPolicy(
            config, latency, token_budget=token_budget, mixed_pace=mixed_pace
        )
        self._by_priority = config.policy in ("priority", "slo_slack")
        self._pressure_high = config.pressure_high
        self._max_running = max_running
        self._block_size = block_size

    def load(
        self,
        *,
        priority: int,
        own: PrefillWork,
        running: int,
        preempted: int,
        decoding: bool,
        kv_utilization: float,
        pool_tokens: int,
        waited: float = 0.0,
        time_left: float | None = None,
        output_seconds: float | None = None,
        others_late: float = 0.0,
    ) -> Load:
        """What a request of ``priority`` finds in front of it.

        Only the ``priority`` and ``slo_slack`` policies let it pass requests of lower priority;
        under the others everything in the queue is ahead of it.
        """
        queued, requests = self.backlog.waiting()
        ahead = queued
        if self._by_priority:
            ahead, requests = self.backlog.waiting(min_priority=priority)
        return Load(
            own=own,
            started=self.backlog.started,
            waiting=ahead,
            behind=queued - ahead,
            waiting_requests=requests,
            running=running,
            decoding=decoding,
            ends_needed=ends_needed(
                running=running,
                ahead=requests + preempted,
                max_running=self._max_running,
                waiting_tokens=ahead.tokens,
                utilization=kv_utilization,
                pressure_high=self._pressure_high,
                pool_tokens=pool_tokens,
            ),
            kv_utilization=kv_utilization,
            waited=waited,
            time_left=time_left,
            output_seconds=output_seconds,
            others_late=others_late,
        )

    def admit(
        self,
        request_id: RequestId,
        load: Load,
        *,
        priority: int,
        ttft_slo_ms: float | None,
        may_refuse: bool = True,
        sibling: bool = False,
    ) -> None:
        """Count a request in, or refuse it.

        Args:
            request_id: The request.
            load: What :meth:`load` said for it.
            priority: Its priority.
            ttft_slo_ms: Its own first-token target, if it brought one.
            may_refuse: Whether it can be refused at all.
            sibling: Whether it waits for another sequence of the same prompt; then it is not
                refused, and attaches all of that prompt but the last block.

        Raises:
            OverloadedError: If its first token is predicted to be late.
        """
        if may_refuse and not sibling:
            decision = self.policy.evaluate(load, priority=priority, ttft_slo_ms=ttft_slo_ms)
            if not decision.admitted:
                raise decision.error()
        if not may_refuse and not sibling:
            self._skip_service.add(request_id)
        work = load.own
        if sibling and work.tokens > self._block_size:
            # A sibling attaches every full prefix block and computes only the tail block.
            stop = (work.squares // work.tokens + work.tokens) // 2
            start = max(0, stop - self._block_size)
            work = PrefillWork.between(start, stop)
        self.backlog.add(request_id, priority=priority, work=work)

    def planned(self, request_id: RequestId, *, left: PrefillWork) -> None:
        """A prefill chunk of the request was planned; ``left`` comes after it."""
        if request_id not in self._skip_service:
            self._since.setdefault(request_id, self._clock())
        self.backlog.start(request_id, left=left)

    def ended(
        self,
        request_id: RequestId,
        *,
        observe: bool = True,
        output: tuple[int, int | None] = (0, None),
    ) -> None:
        """The request ended, in whatever state it was.

        Args:
            request_id: The finished request.
            observe: Whether its duration should update ``service_seconds`` (``False`` for
                aborts, errors, or timeouts that cut a request short).
            output: The tokens it produced, and the most it was allowed to.
        """
        self.backlog.drop(request_id)
        self._skip_service.discard(request_id)
        since = self._since.pop(request_id, None)
        if observe and since is not None:
            self._latency.observe_service(self._clock() - since)
            if output[1] is not None:
                self._latency.observe_output(output[0], output[1])


def _whole_seconds(seconds: float) -> int:
    return max(1, min(_MAX_RETRY_AFTER, math.ceil(seconds)))
