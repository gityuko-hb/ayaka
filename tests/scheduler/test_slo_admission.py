"""Admission by predicted first-token time: what is counted, who is refused, and when it stops."""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import ConfigError, OverloadedError
from ayaka.core.types import ForwardMode, RequestId
from ayaka.scheduler.roofline import HardwareProfile, OnlineRooflineSwitcher, SpilledSegment
from ayaka.scheduler.scheduler import Scheduler
from ayaka.scheduler.slo_admission import (
    AdmissionGate,
    Load,
    OnlineLatencyModel,
    PrefillBacklog,
    PrefillWork,
    SloAdmissionDecision,
    SloAdmissionPolicy,
    ends_needed,
)
from fake_runner import BLOCK_SIZE, FakeRunner, StepLoop, make_kv, make_request, rid

if TYPE_CHECKING:
    from ayaka.kvcache.manager import PrefixLookup

pytestmark = pytest.mark.unit


def _measured(
    *, per_token: float = 0.001, decode: float = 0.01, samples: int = 8
) -> OnlineLatencyModel:
    latency = OnlineLatencyModel()
    for _ in range(samples):
        latency.observe_prefill(PrefillWork.between(0, 1000), 1000 * per_token)
    latency.observe_decode(decode)
    return latency


def _policy(latency: OnlineLatencyModel | None = None, **config: object) -> SloAdmissionPolicy:
    options: dict[str, object] = {"slo_admission": True, "default_ttft_slo_ms": 1000.0, **config}
    return SloAdmissionPolicy(
        SchedulerConfig(**options),  # pyright: ignore[reportArgumentType]
        latency or _measured(),
        token_budget=1000,
    )


def _gate(scheduler: Scheduler) -> AdmissionGate:
    gate = scheduler._gate  # pyright: ignore[reportPrivateUsage]
    assert gate is not None
    return gate


def _work(tokens: int) -> PrefillWork:
    return PrefillWork.between(0, tokens)


def _waiting(tokens: int, own: int = 0) -> Load:
    return Load(own=_work(own), waiting=_work(tokens), waiting_requests=1, running=1)


# -- the backlog ---------------------------------------------------------------------------


def test_the_backlog_follows_a_request_from_the_queue_to_its_end() -> None:
    backlog = PrefillBacklog()
    backlog.add(rid("a"), priority=0, work=_work(100))
    backlog.add(rid("b"), priority=5, work=_work(30))
    assert backlog.waiting() == (_work(100) + _work(30), 2)
    assert backlog.waiting(min_priority=1) == (_work(30), 1)

    backlog.start(rid("a"), left=PrefillWork.between(40, 100))
    assert backlog.started == PrefillWork(60, 100**2 - 40**2)
    assert backlog.waiting() == (_work(30), 1)

    backlog.start(rid("a"), left=PrefillWork())  # its prompt is computed
    backlog.start(rid("a"), left=_work(110))  # preempted while decoding: prompt and output again
    assert backlog.started == _work(110)

    backlog.drop(rid("a"))
    backlog.drop(rid("b"))
    backlog.drop(rid("b"))
    assert (backlog.started, backlog.waiting(), len(backlog)) == (
        PrefillWork(),
        (PrefillWork(), 0),
        0,
    )


@pytest.mark.parametrize("policy", ["fcfs", "priority", "cache_aware", "slo_slack"])
@pytest.mark.parametrize("seed", range(4))
def test_the_backlog_of_a_scheduler_is_what_its_requests_still_have_to_compute(
    policy: str, seed: int
) -> None:
    rng = random.Random(seed)  # noqa: S311  # not security
    config = SchedulerConfig(
        policy=policy,  # pyright: ignore[reportArgumentType]
        slo_admission=True,
        max_tokens_per_step=12,
    )
    kv = make_kv(num_blocks=17, max_requests=3)
    scheduler = Scheduler(config, kv)
    loop = StepLoop(scheduler, FakeRunner(), kv)
    names = [f"r{i}" for i in range(12)]
    for name in names:
        scheduler.add_request(
            make_request(name, rng.randint(1, 30), max_tokens=9, priority=rng.randint(-1, 1))
        )
    backlog = _gate(scheduler).backlog
    while scheduler.has_unfinished:
        if rng.random() < 0.1:
            scheduler.abort(rid(rng.choice(names)))
        loop.step()
        live = [r for n in names if (r := scheduler.get(rid(n))) is not None]
        queued = [r for r in live if r.row < 0 and not r.resuming]
        prefilling = [r for r in live if r.is_prefilling and r not in queued]
        assert backlog.waiting() == (
            sum((_work(r.prompt_length) for r in queued), PrefillWork()),
            len(queued),
        )
        assert backlog.started == sum(
            (PrefillWork.between(r.computed, r.prefill_target) for r in prefilling),
            PrefillWork(),
        )
    assert len(backlog) == 0


# -- the policy ----------------------------------------------------------------------------


def test_an_idle_engine_admits_any_prompt() -> None:
    # Its own prompt alone takes twenty times the target: asking again later changes nothing.
    assert _policy().evaluate(Load(own=_work(20_000)), priority=0, ttft_slo_ms=None).admitted


def test_a_long_prompt_behind_nothing_but_decoding_is_admitted() -> None:
    load = Load(own=_work(20_000), running=2, decoding=True)

    assert _policy().evaluate(load, priority=0, ttft_slo_ms=None).admitted


def test_work_ahead_past_the_target_refuses_and_says_when_to_retry() -> None:
    decision = _policy().evaluate(_waiting(5000, own=100), priority=0, ttft_slo_ms=None)

    assert decision.reason == "predicted_ttft_slo_exceeded"
    assert decision.predicted_ttft_ms == pytest.approx(5100)
    assert decision.mlu == pytest.approx(5.1)
    assert decision.retry_after_s == 5  # 5.1 s predicted, 0.9 s of it acceptable
    error = decision.error()
    assert error.context["retry_after_s"] == 5
    assert error.context["reason"] == "predicted_ttft_slo_exceeded"


def test_nothing_is_refused_before_enough_was_measured() -> None:
    for latency in (OnlineLatencyModel(), _measured(samples=7)):
        policy = _policy(latency)
        assert policy.evaluate(_waiting(50_000), priority=0, ttft_slo_ms=None).admitted


def test_a_request_without_a_target_is_admitted() -> None:
    policy = _policy(default_ttft_slo_ms=None)

    assert policy.evaluate(_waiting(50_000), priority=0, ttft_slo_ms=None).admitted
    assert not policy.evaluate(_waiting(50_000), priority=0, ttft_slo_ms=500.0).admitted


def test_the_answer_does_not_flip_around_the_target() -> None:
    policy = _policy()
    loads = [1050, 1090, 1110, 1050, 950, 910, 890, 950, 1090, 1110]

    admitted = [
        policy.evaluate(_waiting(tokens), priority=0, ttft_slo_ms=None).admitted for tokens in loads
    ]

    # Refusing starts above 1.10 and ends below 0.90; in between the last answer stands.
    assert admitted == [True, True, False, False, False, False, True, True, True, False]


def test_a_client_with_an_impossible_target_is_refused_alone() -> None:
    policy = _policy()

    assert not policy.evaluate(_waiting(1000), priority=0, ttft_slo_ms=1.0).admitted
    assert policy.evaluate(_waiting(1000), priority=0, ttft_slo_ms=None).admitted


def test_background_work_gives_way_first() -> None:
    policy = _policy()

    assert not policy.evaluate(_waiting(900), priority=-1, ttft_slo_ms=None).admitted
    assert policy.evaluate(_waiting(900), priority=0, ttft_slo_ms=None).admitted


def test_kv_pressure_refuses_background_work_only() -> None:
    policy = _policy(default_ttft_slo_ms=None)
    load = Load(own=_work(10), running=2, kv_utilization=0.85)

    refused = policy.evaluate(load, priority=-1, ttft_slo_ms=None)

    assert refused.reason == "kv_pressure"
    assert "background" in str(refused.error())
    assert policy.evaluate(load, priority=0, ttft_slo_ms=None).admitted


def test_decode_steps_between_prefill_steps_are_counted() -> None:
    policy = _policy(_measured(decode=0.5), max_consecutive_prefills=2)
    load = Load(own=_work(2000), started=_work(4000), running=2, decoding=True)

    # Four steps ahead and two of its own, with a decode step after every second one.
    assert policy.predict(load) == (pytest.approx(6.0 + 3 * 0.5), pytest.approx(4.0 + 2 * 0.5))


def test_the_step_of_a_request_is_filled_with_the_prompts_behind_it() -> None:
    policy = _policy()
    alone = Load(own=_work(300), running=1)
    shared = Load(own=_work(300), behind=_work(5000), running=1)
    few = Load(own=_work(300), behind=_work(200), running=1)

    # One step of 1000 tokens answers it, whoever else is in it; waiting would not change that.
    assert policy.predict(alone) == (pytest.approx(0.3), 0.0)
    assert policy.predict(shared) == (pytest.approx(1.0), 0.0)
    assert policy.predict(few) == (pytest.approx(0.5), 0.0)
    assert policy.evaluate(shared, priority=0, ttft_slo_ms=10.0).admitted


def test_a_request_without_a_place_waits_for_others_to_end() -> None:
    latency = _measured()
    policy = _policy(latency)
    load = Load(own=_work(100), running=4, decoding=True, ends_needed=2)
    assert policy.evaluate(load, priority=0, ttft_slo_ms=None).admitted  # no end seen yet

    latency.observe_service(12.0)  # with four running, one ends every three seconds

    decision = policy.evaluate(load, priority=0, ttft_slo_ms=None)
    assert decision.predicted_ttft_ms == pytest.approx(6100)
    assert not decision.admitted


def test_the_time_a_request_already_waited_counts() -> None:
    policy = _policy()
    load = _waiting(600, own=100)
    assert policy.evaluate(load, priority=0, ttft_slo_ms=None).admitted

    late = policy.evaluate(replace(load, waited=0.5), priority=0, ttft_slo_ms=None)
    alone = policy.evaluate(
        Load(own=_work(100), running=1, waited=5.0), priority=0, ttft_slo_ms=None
    )

    assert late.predicted_ttft_ms == pytest.approx(1200)
    assert not late.admitted
    assert alone.admitted  # nothing is ahead of it any more


def test_the_time_a_request_runs_is_measured_from_its_first_chunk_to_its_end() -> None:
    now = [0.0]
    kv = make_kv()
    scheduler = Scheduler(
        SchedulerConfig(slo_admission=True, max_running=1), kv, clock=lambda: now[0]
    )
    loop = StepLoop(scheduler, FakeRunner(), kv)
    scheduler.add_request(make_request("first", 4, max_tokens=3))
    scheduler.add_request(make_request("queued", 4))
    now[0] = 5.0  # waiting is not running
    loop.step()
    scheduler.abort(rid("queued"))  # never ran, so it says nothing
    assert scheduler.latency.service_seconds is None

    now[0] = 7.0
    loop.run()

    assert scheduler.latency.service_seconds == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("running", "ahead", "waiting_tokens", "utilization", "expected"),
    [
        (0, 3, 9000, 0.0, 0),  # nothing runs: the head is always admitted
        (2, 0, 0, 0.2, 0),
        (4, 0, 0, 0.2, 1),  # every place is taken
        (4, 2, 0, 0.2, 3),
        (2, 0, 0, 0.8, 1),  # admission pauses at the watermark
        (2, 1, 500, 0.4, 1),  # the prompt ahead takes KV up to the watermark
        (2, 1, 900, 0.4, 3),
    ],
)
def test_ends_needed(
    running: int, ahead: int, waiting_tokens: int, utilization: float, expected: int
) -> None:
    assert (
        ends_needed(
            running=running,
            ahead=ahead,
            max_running=4,
            waiting_tokens=waiting_tokens,
            utilization=utilization,
            pressure_high=0.8,
            pool_tokens=1000,
        )
        == expected
    )


@pytest.mark.parametrize(
    "options",
    [
        {"slo_admit_margin": 1.2},
        {"slo_admit_margin": 0.0},
        {"default_ttft_slo_ms": 0.0},
        {"default_ttft_slo_ms": float("inf")},
    ],
)
def test_the_config_checks_its_ranges(options: dict[str, float]) -> None:
    with pytest.raises(ConfigError):
        SchedulerConfig(**options)  # pyright: ignore[reportArgumentType]


# -- the scheduler -------------------------------------------------------------------------


def _busy(**config: object) -> Scheduler:
    """A scheduler with a prompt half computed and another one queued, 1 ms per token."""
    options: dict[str, object] = {
        "slo_admission": True,
        "default_ttft_slo_ms": 20.0,
        "max_tokens_per_step": 16,
        **config,
    }
    kv = make_kv(num_blocks=129, max_requests=4, max_blocks=32, prefix=True)
    scheduler = Scheduler(
        SchedulerConfig(**options),  # pyright: ignore[reportArgumentType]
        kv,
        clock=lambda: 0.0,
    )
    for _ in range(8):
        scheduler.latency.observe_prefill(_work(1000), 1.0)
    scheduler.add_request(make_request("running", 48))
    StepLoop(scheduler, FakeRunner(), kv).step()
    return scheduler


def test_a_refused_request_leaves_no_trace() -> None:
    scheduler = _busy()
    before = (scheduler.num_waiting, scheduler.num_running, len(_gate(scheduler).backlog))  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(OverloadedError, match="first token is predicted") as refused:
        scheduler.add_request(make_request("late", 8))

    assert refused.value.context["predicted_ttft_ms"] == pytest.approx(40.0)
    assert scheduler.get(rid("late")) is None
    assert scheduler.take_events() == ()
    after = (scheduler.num_waiting, scheduler.num_running, len(_gate(scheduler).backlog))  # pyright: ignore[reportPrivateUsage]
    assert after == before
    scheduler.add_request(make_request("late", 8), may_refuse=False)  # the id is free


def test_the_same_scheduler_without_the_switch_admits_everything() -> None:
    scheduler = _busy(slo_admission=False)

    scheduler.add_request(make_request("late", 8))

    assert scheduler.num_waiting == 1


def test_a_cached_prompt_is_predicted_by_what_is_left_of_it() -> None:
    scheduler = _busy(default_ttft_slo_ms=None)
    shared = scheduler.get(rid("running"))
    assert shared is not None
    # 32 tokens of the running prompt are left, so a target of 60 ms leaves 34 for its own.
    warm = replace(make_request("warm", 48), prompt_token_ids=shared.prompt, ttft_slo_ms=60.0)
    cold = replace(make_request("cold", 48), ttft_slo_ms=60.0)
    with pytest.raises(OverloadedError):
        scheduler.add_request(cold)

    scheduler.add_request(warm)

    live = scheduler.get(rid("warm"))
    assert live is not None
    assert live.prefill_seconds == pytest.approx(0.048 - 4 * BLOCK_SIZE / 1000)


@pytest.mark.parametrize(("policy", "admitted"), [("fcfs", False), ("priority", True)])
def test_only_requests_that_go_first_count_as_ahead(policy: str, admitted: bool) -> None:
    scheduler = _busy(policy=policy, default_ttft_slo_ms=None)
    scheduler.add_request(make_request("batch", 100))  # without a target, so it is admitted
    urgent = replace(make_request("urgent", 4, priority=1), ttft_slo_ms=50.0)

    if admitted:
        scheduler.add_request(urgent)
    else:
        with pytest.raises(OverloadedError):
            scheduler.add_request(urgent)


# -- prediction against the schedule that follows ------------------------------------------


def _prefill_time(start: int, rows: int) -> float:
    """Seconds of a chunk: a step's fixed cost is added once per step by the caller."""
    return rows * 0.0002 + (rows * (2 * start + rows)) * 2e-8


@dataclass
class _Simulation:
    """A scheduler on a clock that a cost formula moves, measured as the engine measures."""

    scheduler: Scheduler
    now: float = 0.0
    first_token: dict[RequestId, float] = field(default_factory=dict[RequestId, float])
    runner: FakeRunner = field(default_factory=FakeRunner)
    chunks: PrefillWork = field(default_factory=PrefillWork)
    since: float = 0.0

    def step(self) -> None:
        step = self.scheduler.schedule()
        if step is None:
            return
        spans = list(zip(step.start_positions, step.rows_per_request, strict=True))
        latency = self.scheduler.latency
        began = self.now
        if step.mode is ForwardMode.PREFILL:
            self.now += 0.004 + sum(_prefill_time(start, rows) for start, rows in spans)
            latency.observe_prefill(
                sum((PrefillWork.between(a, a + n) for a, n in spans), PrefillWork()),
                self.now - began,
            )
        else:
            self.now += 0.02 + 0.001 * step.num_rows
            latency.observe_decode(self.now - began)
        self.scheduler.update(self.runner.execute(step))
        for event in self.scheduler.take_events():
            if event.token_ids:
                self.first_token.setdefault(event.request_id, self.now)


@pytest.mark.parametrize("policy_name", ["fcfs", "priority"])
@pytest.mark.parametrize("seed", range(4))
def test_predictions_match_the_schedule_that_follows(
    seed: int, policy_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = random.Random(seed)  # noqa: S311  # not security
    kv = make_kv(num_blocks=20_001, max_requests=6, max_blocks=6000)
    simulation: _Simulation
    config = SchedulerConfig(
        slo_admission=True,
        max_tokens_per_step=2048,
        policy=policy_name,  # pyright: ignore[reportArgumentType]
    )
    scheduler = Scheduler(config, kv, clock=lambda: simulation.now)
    simulation = _Simulation(scheduler)
    for index in range(10):  # measured first, one at a time
        scheduler.add_request(make_request(f"warm{index}", 400 * (index + 1), max_tokens=3))
        while scheduler.has_unfinished:
            simulation.step()
    predicted: dict[RequestId, float] = {}
    arrived: dict[RequestId, float] = {}
    policy = _gate(scheduler).policy
    evaluate = policy.evaluate
    loads: list[Load] = []

    def recording(load: Load, *, priority: int, ttft_slo_ms: float | None) -> SloAdmissionDecision:
        loads.append(load)
        return evaluate(load, priority=priority, ttft_slo_ms=ttft_slo_ms)

    monkeypatch.setattr(policy, "evaluate", recording)
    for index in range(80):
        name = rid(f"q{index}")
        urgent = index % 4 == 0
        length = rng.randint(64, 800) if urgent else rng.randint(500, 16_000)
        scheduler.add_request(
            make_request(name, length, max_tokens=rng.randint(5, 40), priority=int(urgent))
        )
        arrived[name] = simulation.now
        prediction = policy.predict(loads[-1])
        assert prediction is not None
        predicted[name] = prediction[0]
        for _ in range(rng.randint(0, 24)):
            simulation.step()
    while scheduler.has_unfinished:
        simulation.step()

    errors = sorted(
        abs(predicted[name] - actual) / actual
        for name in predicted
        if (actual := simulation.first_token[name] - arrived[name]) > 0
    )
    assert len(errors) == 80
    assert errors[len(errors) // 2] < 0.25
    if policy_name == "fcfs":  # under priority a later urgent request may still go first
        assert errors[int(0.9 * len(errors))] < 0.5


def test_ends_needed_never_exceeds_running_plus_ahead() -> None:
    """One running request with a single block must not predict 64 ends when only 2 exist."""
    assert (
        ends_needed(
            running=1,
            ahead=1,
            max_running=4,
            waiting_tokens=9000,
            utilization=0.0016,
            pressure_high=0.8,
            pool_tokens=10_000,
        )
        == 2
    )


def test_recover_from_oom_restores_prefill_backlog() -> None:
    """Surviving prefill requests rolled back by OOM return to ``backlog.started``."""
    from ayaka.core.errors import ErrorInfo

    kv = make_kv(num_blocks=129, max_requests=4, max_blocks=32)
    scheduler = Scheduler(
        SchedulerConfig(slo_admission=True, max_tokens_per_step=64), kv, clock=lambda: 0.0
    )
    scheduler.add_request(make_request("r1", 32))
    step = scheduler.schedule()
    assert step is not None
    # Planning the final chunk dropped r1 from backlog.started; OOM must put it back.
    assert _gate(scheduler).backlog.started == PrefillWork()

    assert scheduler.recover_from_oom(ErrorInfo(code="out_of_memory", message="oom"))
    assert _gate(scheduler).backlog.started == PrefillWork.between(0, 32)


def test_background_margin_never_exceeds_interactive_margin() -> None:
    policy = _policy(slo_admit_margin=0.60, slo_reject_margin=0.80)
    assert not policy.evaluate(_waiting(820), priority=0, ttft_slo_ms=None).admitted
    assert not policy.evaluate(_waiting(820), priority=-1, ttft_slo_ms=None).admitted


def test_aborted_and_non_finite_samples_do_not_poison_estimates() -> None:
    model = OnlineLatencyModel()
    model.observe_prefill(PrefillWork.between(0, 128), float("nan"))
    model.observe_prefill(PrefillWork.between(0, 128), float("inf"))
    model.observe_decode(float("nan"))
    model.observe_decode(float("inf"))
    model.observe_service(float("nan"))
    model.observe_service(float("inf"))
    assert model.prefill_samples == 0
    assert model.decode_step_seconds is None
    assert model.service_seconds is None

    now = [0.0]
    kv = make_kv()
    scheduler = Scheduler(
        SchedulerConfig(slo_admission=True, max_running=2), kv, clock=lambda: now[0]
    )
    loop = StepLoop(scheduler, FakeRunner(), kv)
    scheduler.add_request(make_request("r1", 4, max_tokens=8))
    loop.step()
    now[0] = 0.05
    scheduler.abort(rid("r1"))
    assert scheduler.latency.service_seconds is None


def test_sibling_uses_tail_block_depth_without_rehashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kv = make_kv(num_blocks=256, max_requests=4, max_blocks=64, prefix=True)
    scheduler = Scheduler(SchedulerConfig(slo_admission=True), kv, clock=lambda: 0.0)
    calls = 0
    original = kv.cached_prefix_lookup

    def counting(token_ids: tuple[int, ...], salt: str | None = None) -> PrefixLookup:
        nonlocal calls
        calls += 1
        return original(token_ids, salt)

    monkeypatch.setattr(kv, "cached_prefix_lookup", counting)
    parent = make_request("p:0", 64)
    sibling = replace(parent, request_id=rid("p:1"), sequence_index=1)
    scheduler.add_request(parent)
    scheduler.add_request(sibling, blocked_on=parent.request_id, may_refuse=False)

    assert calls == 1
    expected_work = PrefillWork.between(0, 64) + PrefillWork.between(64 - BLOCK_SIZE, 64)
    assert _gate(scheduler).backlog.waiting() == (expected_work, 2)


def test_mixed_budget_prediction_uses_smaller_chunk_and_per_step_decode() -> None:
    model = OnlineLatencyModel()
    model.observe_prefill(_work(1000), 1.0)  # 1 ms/token
    model.observe_decode(0.05)  # 50 ms per decode step
    model.observe_service(2.0)

    config = SchedulerConfig(
        slo_admission=True,
        step_composer="mixed_budget",
        tpot_slo_ms=100.0,
        max_tokens_per_step=1024,
    )
    policy = SloAdmissionPolicy(
        config,
        model,
        token_budget=1024,
        mixed_chunk_budget=lambda _batch: 64,
    )
    load = Load(
        own=_work(128),
        waiting=_work(128),
        waiting_requests=1,
        running=1,
        decoding=True,
    )
    predicted, wait = policy.predict(load) or (0.0, 0.0)
    # 128 waiting tokens at 64/step -> 2 mixed steps (0.128s prefill + 2*0.05s decode = 0.228s).
    # 128 own tokens at 64/step -> 2 more mixed steps (0.128s prefill + 2*0.05s decode = 0.228s).
    assert wait == pytest.approx(0.228)
    assert predicted == pytest.approx(0.456)

    # Zero mixed headroom while decoding means prefill must wait at least one service end.
    zero_headroom = SloAdmissionPolicy(
        config,
        model,
        token_budget=1024,
        mixed_chunk_budget=lambda _batch: 0,
    )
    _, zero_wait = zero_headroom.predict(load) or (0.0, 0.0)
    assert zero_wait == pytest.approx(2.0)


def test_promote_cost_from_ram_and_ssd_raises_predicted_ttft_and_rejects_under_load() -> None:
    latency = _measured(per_token=0.001)
    latency.observe_transfer("ram", 4_000_000_000, busy_seconds=0.5, total_seconds=1.0)  # 4 GB/s
    latency.observe_transfer("ssd", 500_000_000, busy_seconds=0.5, total_seconds=1.0)  # 0.5 GB/s
    policy = _policy(latency, default_ttft_slo_ms=1000.0)

    vram_load = Load(own=_work(100), waiting=_work(400), waiting_requests=1, running=1)
    assert policy.evaluate(vram_load, priority=0, ttft_slo_ms=None).admitted

    # Same work ahead, but 400 MB on SSD adds 0.8s promote cost -> 1.3s > 1.1s reject margin.
    ssd_load = replace(vram_load, promote_ssd_bytes=400_000_000)
    decision = policy.evaluate(ssd_load, priority=0, ttft_slo_ms=None)
    assert not decision.admitted
    assert decision.reason == "predicted_ttft_slo_exceeded"
    assert decision.predicted_ttft_ms == pytest.approx(1300.0)

    # An idle engine still admits even with heavy SSD promote cost.
    idle_ssd = Load(own=_work(100), promote_ssd_bytes=400_000_000)
    assert policy.evaluate(idle_ssd, priority=0, ttft_slo_ms=None).admitted


def test_roofline_floor_raises_predicted_ttft_when_weights_are_spilled() -> None:
    latency = _measured(per_token=0.00001, decode=0.005)
    switcher = OnlineRooflineSwitcher(
        HardwareProfile(
            bw_pcie_bps=10e9,
            bw_cpu_bps=10e9,
            bw_dram_total_bps=10e9,
            f_cpu_flops=1e12,
            t_sync_s=0.0,
        ),
        ema_alpha=1.0,
    )
    # 500 MB spilled MoE segment -> 50 ms streaming/hybrid floor per step.
    seg = SpilledSegment(nbytes=500_000_000, bits=16.0, num_sync_points=0, is_moe=True)
    latency.attach_roofline(switcher, decode_segment=seg, prefill_segment=seg)

    policy = _policy(latency, max_consecutive_prefills=1)
    # 1000 waiting + 1000 own at budget=1000 -> two prefill steps where the 50 ms floor dominates.
    load = Load(own=_work(1000), waiting=_work(1000), waiting_requests=1, running=1, decoding=True)
    predicted, wait = policy.predict(load) or (0.0, 0.0)
    # 1 waiting prefill step (50 ms) + 1 decode step (50 ms) = 100 ms wait;
    # 1 own prefill step (50 ms) + 1 decode step (50 ms) = 100 ms own -> 200 ms total.
    assert wait == pytest.approx(0.10, rel=1e-3)
    assert predicted == pytest.approx(0.20, rel=1e-3)
