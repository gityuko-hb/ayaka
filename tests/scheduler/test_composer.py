"""Unit tests for StepComposer strategies: StrictSplitComposer and MixedBudgetComposer."""

from __future__ import annotations

from dataclasses import replace

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.multimodal import ImageInput, ImageSpan
from ayaka.core.types import ForwardMode, KVLayoutKind, RequestId
from ayaka.kvcache.manager import KVCacheManager
from ayaka.kvcache.pressure import PressureThresholds
from ayaka.kvcache.state_slots import StateSlotPool
from ayaka.kvcache.storage.spec import KVGroup, KVSpec
from ayaka.scheduler.composer import MixedBudgetComposer, StepComposer, StrictSplitComposer
from ayaka.scheduler.scheduler import Scheduler
from ayaka.scheduler.step import StepInput, StepOutput
from ayaka.scheduler.step_costs import DecodeWork, StepCosts
from ayaka.utils.dtypes import DType
from fake_runner import BLOCK_SIZE, FakeRunner, expected_tokens, make_kv, make_request, token_at

pytestmark = pytest.mark.unit


class _Clock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def _execute_mixed_step(runner: FakeRunner, step: StepInput) -> StepOutput:
    """Execute PREFILL, DECODE, VERIFY, or MIXED steps deterministically."""
    if step.mode is not ForwardMode.MIXED:
        return runner.execute(step)
    tokens: list[tuple[int, ...]] = []
    for index, request_id in enumerate(step.request_ids):
        rows = step.rows_per_request[index]
        start = step.start_positions[index]
        if index < step.prefill_count:
            if step.need_logits[index]:
                tokens.append((token_at(request_id, start + rows),))
            else:
                tokens.append(())
        else:
            tokens.append((token_at(request_id, start + 1),))
    return StepOutput(step_id=step.step_id, request_ids=step.request_ids, tokens=tuple(tokens))


@pytest.mark.unit
def test_scheduler_defaults_to_strict_split_composer() -> None:
    kv = make_kv(num_blocks=32, max_requests=4, max_blocks=16)
    scheduler = Scheduler(SchedulerConfig(max_tokens_per_step=16), kv, clock=_Clock())
    assert isinstance(scheduler._composer, StrictSplitComposer)
    assert isinstance(scheduler._composer, StepComposer)


@pytest.mark.unit
def test_strict_split_composer_never_mixes_and_enforces_prefill_streak() -> None:
    kv = make_kv(num_blocks=32, max_requests=4, max_blocks=16)
    clock = _Clock()
    scheduler = Scheduler(
        SchedulerConfig(max_running=4, max_tokens_per_step=4, max_consecutive_prefills=1),
        kv,
        clock=clock,
        composer=StrictSplitComposer(max_consecutive_prefills=1),
    )
    runner = FakeRunner(kv)

    r1 = make_request("r1", 4, max_tokens=4)
    r2 = make_request("r2", 8, max_tokens=2)
    scheduler.add_request(r1)

    step1 = scheduler.schedule()
    assert step1 is not None
    assert step1.mode is ForwardMode.PREFILL
    assert step1.prefill_count == 1
    scheduler.update(runner.execute(step1))

    # r1 is now ready to decode and prefill_streak == 1 == max_consecutive_prefills.
    scheduler.add_request(r2)
    step2 = scheduler.schedule()
    assert step2 is not None
    assert step2.mode is ForwardMode.DECODE
    assert step2.prefill_count == 0
    assert step2.request_ids == (r1.request_id,)
    scheduler.update(runner.execute(step2))

    # After decode resets the streak, r2 gets a pure PREFILL step (never MIXED).
    step3 = scheduler.schedule()
    assert step3 is not None
    assert step3.mode is ForwardMode.PREFILL
    assert step3.request_ids == (r2.request_id,)
    scheduler.update(runner.execute(step3))
    kv.check_integrity()


@pytest.mark.unit
def test_mixed_budget_composer_schedules_and_commits_mixed_steps_end_to_end() -> None:
    kv = make_kv(num_blocks=32, max_requests=4, max_blocks=16)
    clock = _Clock()
    composer = MixedBudgetComposer()
    scheduler = Scheduler(
        SchedulerConfig(max_running=4, max_tokens_per_step=16),
        kv,
        clock=clock,
        composer=composer,
    )
    runner = FakeRunner(kv)

    r_decode = make_request("dec", 4, max_tokens=4)
    r_prefill = make_request("pre", 12, max_tokens=2)
    scheduler.add_request(r_decode)

    # First step prefills r_decode (pure PREFILL since nothing is decoding yet).
    step1 = scheduler.schedule()
    assert step1 is not None
    assert step1.mode is ForwardMode.PREFILL
    scheduler.update(_execute_mixed_step(runner, step1))
    emitted: dict[object, list[int]] = {r_decode.request_id: [], r_prefill.request_id: []}
    for ev in scheduler.take_events():
        emitted[ev.request_id].extend(ev.token_ids)

    # The first decode step goes alone, so that what it takes is known. Then they share steps.
    scheduler.add_request(r_prefill)
    alone = scheduler.schedule()
    assert alone is not None
    assert (alone.mode, alone.request_ids) == (ForwardMode.DECODE, (r_decode.request_id,))
    scheduler.update(_execute_mixed_step(runner, alone))
    for ev in scheduler.take_events():
        emitted[ev.request_id].extend(ev.token_ids)
    step2 = scheduler.schedule()
    assert step2 is not None
    assert step2.mode is ForwardMode.MIXED
    assert step2.prefill_count == 1
    assert step2.request_ids == (r_prefill.request_id, r_decode.request_id)
    assert step2.rows_per_request[1] == 1
    scheduler.update(_execute_mixed_step(runner, step2))
    for ev in scheduler.take_events():
        emitted[ev.request_id].extend(ev.token_ids)

    # Drain remaining steps and verify exact token parity and clean KV books.
    while scheduler.has_unfinished:
        step = scheduler.schedule()
        assert step is not None
        scheduler.update(_execute_mixed_step(runner, step))
        for ev in scheduler.take_events():
            emitted[ev.request_id].extend(ev.token_ids)

    assert tuple(emitted[r_decode.request_id]) == expected_tokens(r_decode)[0]
    assert tuple(emitted[r_prefill.request_id]) == expected_tokens(r_prefill)[0]
    kv.check_integrity()


def test_custom_composer_is_recognized_without_registration() -> None:
    class CustomComposer:
        def compose(self, **kwargs: object) -> None:
            return None

    assert isinstance(CustomComposer(), StepComposer)
    assert issubclass(CustomComposer, StepComposer)
    assert not isinstance(object(), StepComposer)


@pytest.mark.unit
def test_mixed_budget_composer_guards_verify_state_and_images() -> None:
    clock = _Clock()
    composer = MixedBudgetComposer(max_consecutive_prefills=1)

    # 1. Never mix prefill into a VERIFY decode step (lookahead > 0).
    kv_verify = make_kv(num_blocks=32, max_requests=4, max_blocks=16)
    sched_verify = Scheduler(
        SchedulerConfig(max_running=4, max_tokens_per_step=16),
        kv_verify,
        clock=clock,
        composer=composer,
    )
    runner_verify = FakeRunner(kv_verify)
    r_dec = make_request("dec", 4, max_tokens=6)
    sched_verify.add_request(r_dec)
    s0 = sched_verify.schedule()
    assert s0 is not None
    sched_verify.update(runner_verify.execute(s0))
    sched_verify.add_request(make_request("wait", 6, max_tokens=2))
    s_verify = sched_verify.schedule({r_dec.request_id: 2})
    assert s_verify is not None
    assert s_verify.mode is ForwardMode.VERIFY
    assert s_verify.prefill_count == 0
    assert s_verify.request_ids == (r_dec.request_id,)

    # 2. Never mix when recurrent state_slots are present: the prompt gets a step of its own.
    spec = KVSpec(
        num_layers=2,
        num_kv_heads=2,
        head_dim=4,
        block_size=BLOCK_SIZE,
        dtype=DType.FP32,
        layout=KVLayoutKind.NHD,
    )
    kv_state = KVCacheManager(
        [KVGroup(layer_ids=(0, 1), spec=spec)],
        [32],
        max_requests=4,
        max_blocks_per_request=16,
        state_slots=StateSlotPool(5),
    )
    sched_state = Scheduler(
        SchedulerConfig(max_running=4, max_tokens_per_step=16),
        kv_state,
        clock=clock,
        composer=composer,
    )
    runner_state = FakeRunner(kv_state)
    sched_state.add_request(make_request("s-dec", 4, max_tokens=6))
    st0 = sched_state.schedule()
    assert st0 is not None
    sched_state.update(runner_state.execute(st0))
    sched_state.add_request(make_request("s-wait", 6, max_tokens=2))
    st1 = sched_state.schedule()
    assert st1 is not None
    assert st1.mode is ForwardMode.DECODE
    assert st1.request_ids == (RequestId("s-dec"),)
    sched_state.update(runner_state.execute(st1))
    st2 = sched_state.schedule()
    assert st2 is not None
    assert (st2.mode, st2.request_ids) == (ForwardMode.PREFILL, (RequestId("s-wait"),))

    # 3. Never mix when either running decode request or waiting prefill carries images.
    kv_img = make_kv(num_blocks=32, max_requests=4, max_blocks=16)
    sched_img = Scheduler(
        SchedulerConfig(max_running=4, max_tokens_per_step=16),
        kv_img,
        clock=clock,
        composer=MixedBudgetComposer(
            max_consecutive_prefills=1, pressure_thresholds=PressureThresholds()
        ),
    )
    runner_img = FakeRunner(kv_img)
    sched_img.add_request(make_request("txt-dec", 4, max_tokens=6))
    im0 = sched_img.schedule()
    assert im0 is not None
    sched_img.update(runner_img.execute(im0))
    img_wait = replace(
        make_request("img-wait", 6, max_tokens=2),
        images=(ImageInput(bytes.fromhex("89504e470d0a1a0a")),),
        image_spans=(ImageSpan(0, 1, 1),),
    )
    sched_img.add_request(img_wait)
    im1 = sched_img.schedule()
    assert im1 is not None
    assert im1.mode is ForwardMode.DECODE
    assert im1.request_ids == (RequestId("txt-dec"),)
    sched_img.update(runner_img.execute(im1))
    im2 = sched_img.schedule()
    assert im2 is not None
    assert (im2.mode, im2.request_ids) == (ForwardMode.PREFILL, (RequestId("img-wait"),))


@pytest.mark.unit
def test_scheduler_config_selects_mixed_budget_composer_and_honors_tbt_slo_ms() -> None:
    kv = make_kv(num_blocks=32, max_requests=4, max_blocks=16)
    clock = _Clock()
    scheduler = Scheduler(
        SchedulerConfig(
            max_running=4,
            max_tokens_per_step=16,
            step_composer="mixed_budget",
            tpot_slo_ms=40.0,
        ),
        kv,
        clock=clock,
    )
    assert isinstance(scheduler.composer, MixedBudgetComposer)
    assert scheduler.composer.tpot_slo_ms == 40.0

    scheduler = Scheduler(
        SchedulerConfig(max_running=4, max_tokens_per_step=32, step_composer="mixed_budget"),
        make_kv(num_blocks=32, max_requests=4, max_blocks=16),
        clock=clock,
    )
    assert isinstance(scheduler.composer, MixedBudgetComposer)
    assert scheduler.composer.tpot_slo_ms is None
    assert scheduler.composer.costs is scheduler.step_costs


def _costs(**milliseconds: float) -> StepCosts:
    """Measured sizes: ``d2=10`` is a decode step of 2 rows, ``m8=12`` a shared one of 8 rows."""
    costs = StepCosts()
    for name, value in (*milliseconds.items(), *milliseconds.items()):  # the first is not trusted
        rows = int(name[1:])
        if name[0] == "d":
            costs.observe(DecodeWork(rows, 100), value / 1000.0)
        else:
            costs.observe(DecodeWork(1, 100), value / 1000.0, prompt_tokens=rows - 1)
    return costs


def _plan_second_step(
    costs: StepCosts, *, tbt_slo_ms: float | None, tpot_slo_ms: float | None = None, others: int = 0
) -> StepInput:
    """The step after one request with the target, and ``others`` without, began to decode."""
    kv = make_kv(num_blocks=200, max_requests=8, max_blocks=64)
    scheduler = Scheduler(
        SchedulerConfig(max_running=8, max_tokens_per_step=64),
        kv,
        composer=MixedBudgetComposer(tpot_slo_ms=tpot_slo_ms, costs=costs),
    )
    runner = FakeRunner(kv)
    asks = [replace(make_request("chat", 4, max_tokens=9), tbt_slo_ms=tbt_slo_ms)]
    asks += [make_request(f"other{index}", 4, max_tokens=9) for index in range(others)]
    for ask in asks:
        scheduler.add_request(ask)
    first = scheduler.schedule()
    assert first is not None
    scheduler.update(runner.execute(first))
    scheduler.add_request(make_request("prompt", 200, max_tokens=2))
    if tbt_slo_ms is None and tpot_slo_ms is None:
        alone = scheduler.schedule()
        assert alone is not None
        scheduler.update(runner.execute(alone))
    step = scheduler.schedule()
    assert step is not None
    return step


@pytest.mark.unit
def test_the_largest_measured_size_under_the_target_is_taken() -> None:
    sizes = {"d1": 10.0, "m2": 12.0, "m4": 12.0, "m8": 13.0, "m16": 14.0, "m32": 20.0}
    step = _plan_second_step(_costs(**sizes), tbt_slo_ms=15.0)
    assert (step.mode, step.num_rows) == (ForwardMode.MIXED, 16)
    # Exactly that many rows: whole blocks would leave part of the step unused.
    assert step.rows_per_request == (15, 1)
    assert _plan_second_step(_costs(**sizes), tbt_slo_ms=25.0).num_rows == 64  # unknown, so tried
    assert _plan_second_step(_costs(**sizes), tbt_slo_ms=11.9).num_rows == 1  # 11.8 at most
    # Without a target the token budget is the only limit, and the server's applies to everybody.
    assert _plan_second_step(_costs(**sizes), tbt_slo_ms=None).num_rows > 64 - BLOCK_SIZE
    assert _plan_second_step(_costs(**sizes), tbt_slo_ms=None, tpot_slo_ms=15.0).num_rows == 16
    assert _plan_second_step(_costs(**sizes), tbt_slo_ms=15.0, tpot_slo_ms=13.5).num_rows == 8


@pytest.mark.unit
def test_a_size_gets_a_second_chance() -> None:
    """Its first step may have captured a graph, and then says nothing about the next."""
    costs = _costs(d1=10.0, m2=12.0, m4=12.0)
    costs.observe(DecodeWork(1, 100), 0.300, prompt_tokens=7)
    assert _plan_second_step(costs, tbt_slo_ms=15.0).num_rows == 8
    costs.observe(DecodeWork(1, 100), 0.290, prompt_tokens=7)
    assert _plan_second_step(costs, tbt_slo_ms=15.0).num_rows == 4


@pytest.mark.unit
def test_a_target_out_of_reach_counts_as_the_nearest_that_is_not(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Holding prompts back cannot make a decode step faster than it is."""
    costs = _costs(d1=10.0, m2=10.5, m4=10.5, m8=10.9, m16=12.0)
    with caplog.at_level("WARNING", logger="ayaka.scheduler.composer"):
        step = _plan_second_step(costs, tbt_slo_ms=5.0)
    assert (step.mode, step.num_rows) == (ForwardMode.MIXED, 8)
    assert "decoding alone takes 10.0 ms" in caplog.text


@pytest.mark.unit
def test_requests_without_a_target_wait_when_their_rows_do_not_fit() -> None:
    # Two rows are over the target, with prompt tokens or without.
    costs = _costs(d1=10.0, d2=20.0, d4=20.0, m2=20.0, m4=20.0)
    step = _plan_second_step(costs, tbt_slo_ms=12.0, others=3)
    assert step.request_ids == (RequestId("chat"),)
    costs = _costs(d1=10.0, d2=20.0, d4=20.0, m2=20.0, m4=20.0, m8=20.0, m16=40.0)
    step = _plan_second_step(costs, tbt_slo_ms=30.0, others=3)
    assert set(step.request_ids) == {"chat", "other0", "other1", "other2", "prompt"}
    assert step.num_rows == 8
