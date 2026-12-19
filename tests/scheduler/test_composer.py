"""Unit tests for StepComposer strategies: StrictSplitComposer and MixedBudgetComposer."""

from __future__ import annotations

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.types import ForwardMode
from ayaka.scheduler.composer import MixedBudgetComposer, StepComposer, StrictSplitComposer
from ayaka.scheduler.scheduler import Scheduler
from ayaka.scheduler.step import StepInput, StepOutput
from fake_runner import FakeRunner, expected_tokens, make_kv, make_request, token_at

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
