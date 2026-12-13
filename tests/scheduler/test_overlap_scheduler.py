"""Unit tests for multi-in-flight overlap scheduling (depth = 1, 2, 3, 4)."""

from __future__ import annotations

from collections import deque

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import EngineError, OutOfMemoryError
from ayaka.core.types import FinishReason, ForwardMode, RequestId
from ayaka.scheduler.scheduler import Scheduler
from ayaka.scheduler.step import StepInput, StepOutput
from fake_runner import FakeRunner, expected_tokens, make_kv, make_request, token_at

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
