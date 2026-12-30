"""Unit tests for multi-in-flight overlap scheduling (depth = 1, 2, 3, 4)."""

from __future__ import annotations

from collections import deque

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import EngineError, OutOfMemoryError
from ayaka.core.params import SamplingParams
from ayaka.core.request import TokenizedRequest
from ayaka.core.types import FinishReason, ForwardMode, RequestId
from ayaka.scheduler.scheduler import CACHE_AWARE_MAX_PASSES, Scheduler
from ayaka.scheduler.step import StepInput, StepOutput
from fake_runner import FakeRunner, expected_tokens, make_kv, make_request, rid, token_at

pytestmark = pytest.mark.unit


class _Clock:
    def __init__(self, start: float = 10.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


@pytest.mark.unit
@pytest.mark.parametrize("depth", [2, 3, 4])
def test_multi_in_flight_decode_parity_and_chained_prev_token_sources(depth: int) -> None:
    kv = make_kv(num_blocks=32, max_requests=4, max_blocks=16)
    scheduler = Scheduler(
        SchedulerConfig(max_running=4, max_tokens_per_step=32, max_in_flight=depth),
        kv,
        clock=_Clock(),
    )
    assert scheduler.max_in_flight == depth
    req = make_request("r1", 4, max_tokens=10)
    scheduler.add_request(req)

    # Step 1: prefill synchronously so request enters running_decode.
    s1 = scheduler.schedule()
    assert s1 is not None
    assert s1.mode is ForwardMode.PREFILL
    assert s1.prev_token_sources == ()
    out1 = StepOutput(
        step_id=s1.step_id,
        request_ids=s1.request_ids,
        tokens=((token_at(req.request_id, 4),),),
    )
    scheduler.update(out1)
    emitted: list[int] = [t for ev in scheduler.take_events() for t in ev.token_ids]

    # Pipeline up to `depth` decode steps in flight simultaneously.
    pending: deque[StepInput] = deque()
    max_observed_depth = 0
    while scheduler.has_unfinished or pending:
        while scheduler.num_in_flight < depth:
            step = scheduler.schedule()
            if step is None:
                break
            pending.append(step)
            max_observed_depth = max(max_observed_depth, scheduler.num_in_flight)
            if len(pending) >= 2:
                prev_step = pending[-2]
                assert step.prev_token_sources == ((prev_step.step_id, 0),)
                assert step.start_positions[0] == prev_step.start_positions[0] + 1
        assert pending
        oldest = pending.popleft()
        pos = oldest.start_positions[0] + 1
        out = StepOutput(
            step_id=oldest.step_id,
            request_ids=oldest.request_ids,
            tokens=((token_at(req.request_id, pos),),),
        )
        scheduler.update(out)
        emitted.extend(t for ev in scheduler.take_events() for t in ev.token_ids)

    assert max_observed_depth == depth
    assert tuple(emitted) == expected_tokens(req)[0]
    assert scheduler.num_in_flight == 0
    assert scheduler.num_awaiting_release == 0
    kv.check_integrity()


@pytest.mark.unit
def test_eos_at_depth_3_defers_kv_free_and_discards_speculative_steps() -> None:
    kv = make_kv(num_blocks=16, max_requests=4, max_blocks=16)
    eos_id = 9999
    scheduler = Scheduler(
        SchedulerConfig(max_running=2, max_tokens_per_step=16, max_in_flight=3),
        kv,
        eos_token_ids=(eos_id,),
        clock=_Clock(),
    )
    req = make_request("early-stop", 4, max_tokens=10)
    scheduler.add_request(req)

    # Prefill step 1 -> enters decode.
    s1 = scheduler.schedule()
    assert s1 is not None
    scheduler.update(StepOutput(step_id=s1.step_id, request_ids=s1.request_ids, tokens=((101,),)))
    scheduler.take_events()

    # Enqueue 3 overlapping decode steps (steps 2, 3, 4), crossing a block boundary (block_size=4).
    s2 = scheduler.schedule()
    s3 = scheduler.schedule()
    s4 = scheduler.schedule()
    assert s2 is not None
    assert s3 is not None
    assert s4 is not None
    assert scheduler.num_in_flight == 3
    assert s2.start_positions == (4,)
    assert s3.start_positions == (5,)
    assert s4.start_positions == (6,)
    assert s3.prev_token_sources == ((s2.step_id, 0),)
    assert s4.prev_token_sources == ((s3.step_id, 0),)

    # Exceeding max_in_flight=3 raises EngineError.
    with pytest.raises(EngineError, match="in flight"):
        scheduler.schedule()

    # Step 2 hits EOS: request finishes, emits EOS, but KV stays in awaiting while s3 & s4 run.
    scheduler.update(
        StepOutput(step_id=s2.step_id, request_ids=s2.request_ids, tokens=((eos_id,),))
    )
    events = scheduler.take_events()
    assert len(events) == 1
    assert events[0].finish_reason is FinishReason.STOP
    assert events[0].token_ids == (eos_id,)
    assert scheduler.num_awaiting_release == 1
    assert kv.has(req.request_id)
    kv.check_integrity()

    # Step 3 speculative output is discarded; KV STILL held for step 4.
    scheduler.update(StepOutput(step_id=s3.step_id, request_ids=s3.request_ids, tokens=((777,),)))
    assert scheduler.take_events() == ()
    assert scheduler.num_awaiting_release == 1
    assert kv.has(req.request_id)
    kv.check_integrity()

    # Step 4 retires: speculative output discarded AND KV finally freed.
    scheduler.update(StepOutput(step_id=s4.step_id, request_ids=s4.request_ids, tokens=((888,),)))
    assert scheduler.take_events() == ()
    assert scheduler.num_awaiting_release == 0
    assert not kv.has(req.request_id)
    kv.check_integrity()


@pytest.mark.unit
def test_abort_and_oom_rollback_across_multiple_in_flight_steps() -> None:
    kv = make_kv(num_blocks=16, max_requests=4, max_blocks=16)
    scheduler = Scheduler(
        SchedulerConfig(max_running=4, max_tokens_per_step=16, max_in_flight=3),
        kv,
        clock=_Clock(),
    )
    runner = FakeRunner(kv)
    r1 = make_request("r1", 4, max_tokens=8)
    r2 = make_request("r2", 4, max_tokens=8)
    scheduler.add_request(r1)
    scheduler.add_request(r2)

    s1 = scheduler.schedule()
    assert s1 is not None
    scheduler.update(runner.execute(s1))
    scheduler.take_events()

    # Schedule 2 overlapping decode steps, then abort r1 while both are in flight.
    s2 = scheduler.schedule()
    s3 = scheduler.schedule()
    assert s2 is not None
    assert s3 is not None
    assert scheduler.abort(r1.request_id)

    # First update ends r1 with CANCELLED, keeps KV in awaiting until s3 retires.
    scheduler.update(
        StepOutput(step_id=s2.step_id, request_ids=s2.request_ids, tokens=((11,), (21,)))
    )
    ev2 = {e.request_id: e for e in scheduler.take_events()}
    assert ev2[r1.request_id].finish_reason is FinishReason.CANCELLED
    assert kv.has(r1.request_id)

    # Trigger OOM on s3: rolls back remaining in-flight state and releases awaiting r1 cleanly.
    oom = OutOfMemoryError("synthetic oom").to_info()
    assert scheduler.recover_from_oom(oom)
    assert scheduler.num_in_flight == 0
    assert not kv.has(r1.request_id)
    live_r2 = scheduler.get(RequestId("r2"))
    assert live_r2 is not None
    assert live_r2.inflight_rows == 0
    kv.check_integrity()


@pytest.mark.unit
def test_verify_lookahead_acts_as_overlap_barrier() -> None:
    kv = make_kv(num_blocks=16, max_requests=4, max_blocks=16)
    scheduler = Scheduler(
        SchedulerConfig(max_running=2, max_tokens_per_step=16, max_in_flight=2),
        kv,
        clock=_Clock(),
    )
    req = make_request("r1", 4, max_tokens=8)
    scheduler.add_request(req)

    s1 = scheduler.schedule()
    assert s1 is not None
    scheduler.update(StepOutput(step_id=s1.step_id, request_ids=s1.request_ids, tokens=((10,),)))

    # A VERIFY step (lookahead > 0) blocks overlapping until drained.
    s2 = scheduler.schedule({req.request_id: 2})
    assert s2 is not None
    assert s2.mode is ForwardMode.VERIFY
    assert scheduler.schedule() is None
    scheduler.update(StepOutput(step_id=s2.step_id, request_ids=s2.request_ids, tokens=((11, 12),)))
    # After drain, plain decode can overlap cleanly again.
    s3 = scheduler.schedule()
    s4 = scheduler.schedule()
    assert s3 is not None
    assert s4 is not None
    assert scheduler.num_in_flight == 2


@pytest.mark.unit
def test_multi_in_flight_mixed_batches_emits_mixed_steps_and_matches_tokens() -> None:
    kv = make_kv(num_blocks=64, max_requests=4, max_blocks=16)
    scheduler = Scheduler(
        SchedulerConfig(
            max_running=4,
            max_tokens_per_step=8,
            max_in_flight=2,
            mixed_batches=True,
        ),
        kv,
        clock=_Clock(),
    )
    runner = FakeRunner(kv)
    r_decode = make_request("dec", 4, max_tokens=6)
    r_prefill = make_request("pre", 14, max_tokens=3)
    scheduler.add_request(r_decode)

    step1 = scheduler.schedule()
    assert step1 is not None
    assert step1.mode is ForwardMode.PREFILL
    scheduler.update(runner.execute(step1))

    scheduler.add_request(r_prefill)
    modes: list[ForwardMode] = []
    emitted: dict[RequestId, list[int]] = {r_decode.request_id: [], r_prefill.request_id: []}
    pending: deque[StepInput] = deque()
    while scheduler.has_unfinished or pending:
        while scheduler.num_in_flight < 2:
            step = scheduler.schedule()
            if step is None:
                break
            modes.append(step.mode)
            if step.mode is ForwardMode.MIXED:
                assert step.prefill_count >= 1
                assert step.request_ids[: step.prefill_count] == (r_prefill.request_id,)
                assert step.request_ids[step.prefill_count :] == (r_decode.request_id,)
            pending.append(step)
        assert pending
        oldest = pending.popleft()
        scheduler.update(_execute_step_mixed(oldest))
        for ev in scheduler.take_events():
            emitted[ev.request_id].extend(ev.token_ids)

    assert ForwardMode.MIXED in modes
    assert tuple(emitted[r_decode.request_id]) == expected_tokens(r_decode)[0]
    assert tuple(emitted[r_prefill.request_id]) == expected_tokens(r_prefill)[0]
    kv.check_integrity()


def _execute_step_mixed(step: StepInput) -> StepOutput:
    tokens: list[tuple[int, ...]] = []
    for index, request_id in enumerate(step.request_ids):
        rows = step.rows_per_request[index]
        start = step.start_positions[index]
        if step.mode is ForwardMode.PREFILL or (
            step.mode is ForwardMode.MIXED and index < step.prefill_count
        ):
            tokens.append((token_at(request_id, start + rows),) if step.need_logits[index] else ())
        else:
            tokens.append((token_at(request_id, start + 1),))
    return StepOutput(step_id=step.step_id, request_ids=step.request_ids, tokens=tuple(tokens))


@pytest.mark.unit
def test_multi_in_flight_mixed_batches_preserves_decode_on_prefill_failure() -> None:
    kv = make_kv(2, max_requests=2)
    scheduler = Scheduler(
        SchedulerConfig(max_tokens_per_step=8, mixed_batches=True, max_in_flight=2),
        kv,
        clock=_Clock(),
    )
    runner = FakeRunner(kv)
    scheduler.add_request(make_request("a", 2, max_tokens=2))
    first = scheduler.schedule()
    assert first is not None
    scheduler.update(runner.execute(first))

    scheduler.add_request(make_request("b", 2, max_tokens=1))
    before = kv.blocks(rid("a"))
    step = scheduler.schedule()
    assert step is not None
    assert step.mode is ForwardMode.DECODE
    assert step.request_ids == (rid("a"),)
    assert kv.blocks(rid("a")) == before
    scheduler.update(runner.execute(step))
    kv.check_integrity()

    next_step = scheduler.schedule()
    assert next_step is not None
    assert next_step.request_ids == (rid("b"),)
    scheduler.update(runner.execute(next_step))
    kv.check_integrity()


@pytest.mark.unit
def test_multi_in_flight_cache_aware_prioritizes_warm_prefix_and_bounds_starvation() -> None:
    kv = make_kv(num_blocks=32, max_requests=4, max_blocks=16, prefix=True)
    scheduler = Scheduler(
        SchedulerConfig(
            max_running=1,
            max_tokens_per_step=32,
            policy="cache_aware",
            max_in_flight=2,
        ),
        kv,
        clock=_Clock(),
    )
    runner = FakeRunner(kv)
    shared = (10, 11, 12, 13, 14, 15, 16, 17)
    warm_seed = _prefix_request("seed", (*shared, 20), max_tokens=1)
    scheduler.add_request(warm_seed)
    s0 = scheduler.schedule()
    assert s0 is not None
    scheduler.update(runner.execute(s0))
    scheduler.take_events()

    cold = make_request("cold", 8, max_tokens=1)
    warm = _prefix_request("warm", (*shared, 30), max_tokens=1)
    scheduler.add_request(cold)
    scheduler.add_request(warm)

    s1 = scheduler.schedule()
    assert s1 is not None
    assert s1.request_ids == (warm.request_id,)
    assert s1.start_positions == (8,)
    cold_obj = scheduler.get(cold.request_id)
    assert cold_obj is not None
    assert cold_obj.passed_over == 1
    scheduler.update(runner.execute(s1))
    scheduler.take_events()

    # Keep passing cold until CACHE_AWARE_MAX_PASSES, then cold must run next despite warm arrivals.
    while cold_obj.passed_over < CACHE_AWARE_MAX_PASSES:
        extra_warm = _prefix_request(
            f"warm-{cold_obj.passed_over}", (*shared, 40 + cold_obj.passed_over), max_tokens=1
        )
        scheduler.add_request(extra_warm)
        step = scheduler.schedule()
        assert step is not None
        assert step.request_ids == (extra_warm.request_id,)
        scheduler.update(runner.execute(step))
        scheduler.take_events()

    extra_last = _prefix_request("warm-after-cap", (*shared, 99), max_tokens=1)
    scheduler.add_request(extra_last)
    forced = scheduler.schedule()
    assert forced is not None
    assert forced.request_ids == (cold.request_id,)
    scheduler.update(runner.execute(forced))
    kv.check_integrity()


def _prefix_request(name: str, tokens: tuple[int, ...], *, max_tokens: int) -> TokenizedRequest:
    return TokenizedRequest(
        request_id=rid(name),
        prompt_token_ids=tokens,
        sampling=SamplingParams(temperature=0.0, max_tokens=max_tokens),
    )
