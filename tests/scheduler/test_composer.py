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
def test_mixed_budget_composer_ewma_formula_and_tpot_slo_clamping() -> None:
    composer = MixedBudgetComposer(
        tpot_slo_ms=20.0,
        ewma_alpha=0.5,
        base_decode_ms=4.0,
        decode_per_req_ms=1.0,
        prefill_ms_per_token=0.5,
    )
    assert isinstance(composer, StepComposer)

    # decode_batch=2 -> t_decode = 6.0 ms -> headroom = 14.0 ms -> floor(14 / 0.5) = 28 tokens.
    assert composer.estimate_decode_ms(2) == pytest.approx(6.0)
    assert composer.prefill_chunk_budget(decode_batch=2, decode_rows=2, total_budget=64) == 28
    # Capped by total_budget - decode_rows = 10.
    assert composer.prefill_chunk_budget(decode_batch=2, decode_rows=2, total_budget=12) == 10

    # Observe slower prefill cost (c_p jumps): headroom in tokens shrinks accordingly.
    # step_ms = 6.0 + 10 * 2.0 = 26.0 -> marginal = 2.0 -> new c_p = 0.5*0.5 + 0.5*2.0 = 1.25.
    composer.observe(decode_batch=2, prefill_tokens=10, step_ms=26.0)
    assert composer.prefill_ms_per_token == pytest.approx(1.25)
    assert composer.prefill_chunk_budget(decode_batch=2, decode_rows=2, total_budget=64) == 11

    # Observe heavy decode step that exceeds SLO -> chunk budget clamps cleanly to 0.
    composer.observe(decode_batch=2, prefill_tokens=0, step_ms=40.0)
    assert composer.estimate_decode_ms(2) > composer.tpot_slo_ms
    assert composer.prefill_chunk_budget(decode_batch=2, decode_rows=2, total_budget=64) == 0


@pytest.mark.unit
def test_mixed_budget_composer_schedules_and_commits_mixed_steps_end_to_end() -> None:
    kv = make_kv(num_blocks=32, max_requests=4, max_blocks=16)
    clock = _Clock()
    composer = MixedBudgetComposer(
        tpot_slo_ms=20.0,
        base_decode_ms=4.0,
        decode_per_req_ms=1.0,
        prefill_ms_per_token=1.0,  # headroom at B=1 is 15 ms -> 15 tokens
    )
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

    # Add r_prefill while r_decode is decoding -> composer emits a MIXED step!
    scheduler.add_request(r_prefill)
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
    composer = MixedBudgetComposer(
        tpot_slo_ms=50.0,
        base_decode_ms=4.0,
        decode_per_req_ms=0.5,
        prefill_ms_per_token=0.5,
    )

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

    # 2. Never mix when recurrent state_slots are present.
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

    # 3. Never mix when either running decode request or waiting prefill carries images.
    kv_img = make_kv(num_blocks=32, max_requests=4, max_blocks=16)
    sched_img = Scheduler(
        SchedulerConfig(max_running=4, max_tokens_per_step=16),
        kv_img,
        clock=clock,
        composer=MixedBudgetComposer(pressure_thresholds=PressureThresholds()),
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

    # Calibrate decode=10ms at B=1 and prefill=1ms/token -> server headroom at 40ms is 30 tokens.
    composer = MixedBudgetComposer(
        tpot_slo_ms=40.0,
        base_decode_ms=9.0,
        decode_per_req_ms=1.0,
        prefill_ms_per_token=1.0,
    )
    tight_scheduler = Scheduler(
        SchedulerConfig(max_running=4, max_tokens_per_step=32, step_composer="mixed_budget"),
        make_kv(num_blocks=32, max_requests=4, max_blocks=16),
        clock=clock,
        composer=composer,
    )
    runner = FakeRunner(tight_scheduler._kv)

    # Interactive request asks for tbt_slo_ms=14.0 -> headroom drops from 30 ms to 4 ms (4 tok).
    interactive = replace(make_request("interactive", 4, max_tokens=4), tbt_slo_ms=14.0)
    background = make_request("bg", 20, max_tokens=2)
    tight_scheduler.add_request(interactive)
    s0 = tight_scheduler.schedule()
    assert s0 is not None
    tight_scheduler.update(_execute_mixed_step(runner, s0))

    tight_scheduler.add_request(background)
    s1 = tight_scheduler.schedule()
    assert s1 is not None
    assert s1.mode is ForwardMode.MIXED
    assert s1.prefill_count == 1
    assert s1.request_ids == (background.request_id, interactive.request_id)
    assert s1.rows_per_request[0] == 4


@pytest.mark.unit
def test_mixed_budget_composer_accounts_for_kv_blocks() -> None:
    composer = MixedBudgetComposer(
        tpot_slo_ms=30.0,
        base_decode_ms=4.0,
        decode_per_req_ms=1.0,
        decode_per_block_ms=0.5,
        prefill_ms_per_token=1.0,
    )
    # decode_batch=2, kv_blocks=20 -> 4 + 2 + 10 = 16 ms -> headroom 14 ms -> 14 tokens.
    assert composer.estimate_decode_ms(2, kv_blocks=20) == pytest.approx(16.0)
    assert (
        composer.prefill_chunk_budget(decode_batch=2, decode_rows=2, total_budget=64, kv_blocks=20)
        == 14
    )
    assert (
        composer.prefill_chunk_budget(
            decode_batch=2, decode_rows=2, total_budget=64, slo_ms=20.0, kv_blocks=20
        )
        == 4
    )
