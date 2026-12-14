"""Unit tests for O(1) Roster structures, InFlight.request_id_set, and expire() fast-skip."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.types import FinishReason, ForwardMode, RequestId
from ayaka.scheduler.queue import RequestQueue
from ayaka.scheduler.request import Request, RequestStatus
from ayaka.scheduler.roster import InFlight, Roster
from ayaka.scheduler.scheduler import Scheduler
from ayaka.scheduler.step import StepOutput
from fake_runner import FakeRunner, make_kv, make_request

pytestmark = pytest.mark.unit


class _Clock:
    def __init__(self, start: float = 10.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


@pytest.mark.unit
def test_inflight_exposes_frozenset_of_request_ids_and_survives_replace() -> None:
    r1, r2 = RequestId("r1"), RequestId("r2")
    flight = InFlight(
        step_id=1,
        mode=ForwardMode.DECODE,
        request_ids=(r1, r2),
        rows=(1, 1),
    )

    assert isinstance(flight.request_id_set, frozenset)
    assert flight.request_id_set == frozenset({r1, r2})
    assert "request_id_set" not in repr(flight)
    assert flight == InFlight(
        step_id=1,
        mode=ForwardMode.DECODE,
        request_ids=(r1, r2),
        rows=(1, 1),
    )

    advanced = replace(flight, advanced=True, prior=(10, 11))
    assert advanced.advanced is True
    assert advanced.prior == (10, 11)
    assert advanced.request_id_set == frozenset({r1, r2})


@pytest.mark.unit
def test_roster_preempted_ordered_dict_preserves_fifo_and_o1_middle_remove() -> None:
    kv = make_kv(num_blocks=16, max_requests=4, max_blocks=8)
    queue = RequestQueue()
    roster = Roster(kv, queue)
    assert isinstance(roster.preempted, OrderedDict)

    reqs = [
        Request.from_tokenized(make_request(f"r{i}", 4, max_tokens=4), arrival=float(i))
        for i in range(3)
    ]
    for req in reqs:
        roster.add(req)
        assert kv.allocate(req.request_id, 4)
        req.row = kv.table.row_of(req.request_id)
        req.move_to(RequestStatus.RUNNING)
        roster.mark_running(req)
        roster.preempt(req, now=1.0)

    assert list(roster.preempted) == [RequestId("r0"), RequestId("r1"), RequestId("r2")]
    assert not roster.running
    assert not roster.running_prefill
    assert not roster.running_decode

    # Finishing a middle preempted request removes it in O(1) while preserving FIFO order.
    roster.finish(reqs[1], FinishReason.CANCELLED, release=True)
    assert list(roster.preempted) == [RequestId("r0"), RequestId("r2")]

    # Shedding the preempted head ends r0 first.
    assert roster.shed_preempted_head()
    assert list(roster.preempted) == [RequestId("r2")]
    kv.check_integrity()


@pytest.mark.unit
def test_roster_expire_skips_queue_and_running_scan_when_no_timeouts_or_deadlines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kv = make_kv(num_blocks=16, max_requests=4, max_blocks=8)
    queue = RequestQueue()
    roster = Roster(kv, queue)

    waiting = Request.from_tokenized(make_request("w", 4, max_tokens=4), arrival=0.0)
    running = Request.from_tokenized(make_request("r", 4, max_tokens=4), arrival=0.0)
    roster.add(waiting)
    queue.push(waiting)
    roster.add(running)
    assert kv.allocate(running.request_id, 4)
    running.row = kv.table.row_of(running.request_id)
    running.move_to(RequestStatus.RUNNING)
    roster.mark_running(running)

    def _forbid_iter() -> None:
        raise AssertionError("expire() must not iterate queue when no timeouts or deadlines exist")

    monkeypatch.setattr(RequestQueue, "__iter__", lambda _self: _forbid_iter())
    roster.expire(now=100.0, queue_timeout=None, preemption_timeout=None)
    assert waiting.request_id in roster.live
    assert running.request_id in roster.running

    # Preemption timeout configured with empty preempted map still fast-skips.
    roster.expire(now=100.0, queue_timeout=None, preemption_timeout=1.0)
    assert waiting.request_id in roster.live
    assert running.request_id in roster.running


@pytest.mark.unit
def test_roster_expire_handles_deadlines_across_states_and_precedence() -> None:
    kv = make_kv(num_blocks=16, max_requests=4, max_blocks=8)
    queue = RequestQueue()
    roster = Roster(kv, queue)

    w = Request.from_tokenized(make_request("w", 4, max_tokens=4), arrival=0.0, deadline=5.0)
    r = Request.from_tokenized(make_request("r", 4, max_tokens=4), arrival=0.0, deadline=5.0)
    p = Request.from_tokenized(make_request("p", 4, max_tokens=4), arrival=0.0, deadline=5.0)

    roster.add(w)
    queue.push(w)
    roster.add(r)
    assert kv.allocate(r.request_id, 4)
    r.row = kv.table.row_of(r.request_id)
    r.move_to(RequestStatus.RUNNING)
    roster.mark_running(r)

    roster.add(p)
    assert kv.allocate(p.request_id, 4)
    p.row = kv.table.row_of(p.request_id)
    p.move_to(RequestStatus.RUNNING)
    roster.mark_running(p)
    roster.preempt(p, now=1.0)

    # At now=6.0, p exceeds both deadline (5.0) and preemption_timeout (2.0); deadline wins.
    roster.expire(now=6.0, queue_timeout=None, preemption_timeout=2.0)

    events = {event.request_id: event for event in roster.take_events()}
    assert set(events) == {RequestId("w"), RequestId("r"), RequestId("p")}
    for event in events.values():
        assert event.finish_reason is FinishReason.TIMEOUT
        assert event.error is not None
        assert event.error.code == "request_timeout"
    assert not roster.live
    assert not roster.preempted
    assert not roster._deadline_requests
    kv.check_integrity()


@pytest.mark.unit
def test_scheduler_tracks_running_prefill_and_running_decode_transitions() -> None:
    kv = make_kv(num_blocks=16, max_requests=4, max_blocks=8)
    clock = _Clock()
    scheduler = Scheduler(
        SchedulerConfig(max_running=2, max_tokens_per_step=4),
        kv,
        clock=clock,
    )
    runner = FakeRunner(kv)

    req = make_request("chunked", 8, max_tokens=3)
    scheduler.add_request(req)

    # Step 1: first prefill chunk (4 of 8 tokens) -> stays in running_prefill.
    step1 = scheduler.schedule()
    assert step1 is not None
    assert step1.mode is ForwardMode.PREFILL
    assert set(scheduler._running_prefill) == {req.request_id}
    assert not scheduler._running_decode
    scheduler.update(runner.execute(step1))
    assert set(scheduler._running_prefill) == {req.request_id}
    assert not scheduler._running_decode

    # Step 2: second prefill chunk finishes prefill -> transitions to running_decode.
    step2 = scheduler.schedule()
    assert step2 is not None
    assert step2.mode is ForwardMode.PREFILL
    scheduler.update(runner.execute(step2))
    assert not scheduler._running_prefill
    assert set(scheduler._running_decode) == {req.request_id}

    # Step 3: decode step runs from running_decode.
    step3 = scheduler.schedule()
    assert step3 is not None
    assert step3.mode is ForwardMode.DECODE
    assert step3.request_ids == (req.request_id,)
    # In-flight abort hits request_id_set and finishes on update.
    assert scheduler.abort(req.request_id)
    scheduler.update(runner.execute(step3))

    assert not scheduler._running
    assert not scheduler._running_prefill
    assert not scheduler._running_decode
    kv.check_integrity()


@pytest.mark.unit
def test_scheduler_mixed_batch_handles_preempted_ordered_dict_and_phase_maps() -> None:
    kv = make_kv(num_blocks=16, max_requests=4, max_blocks=8)
    clock = _Clock()
    scheduler = Scheduler(
        SchedulerConfig(max_running=3, max_tokens_per_step=8, mixed_batches=True),
        kv,
        clock=clock,
    )
    runner = FakeRunner(kv)

    decoding = make_request("dec", 4, max_tokens=6)
    resumed = make_request("res", 4, max_tokens=4)
    scheduler.add_request(decoding)
    scheduler.add_request(resumed)

    # Prefill both requests so both enter running_decode.
    step1 = scheduler.schedule()
    assert step1 is not None
    scheduler.update(runner.execute(step1))
    assert set(scheduler._running_decode) == {decoding.request_id, resumed.request_id}
    assert not scheduler._running_prefill

    # Preempt "res" so roster.preempted holds an OrderedDict entry while "dec" decodes.
    res_live = scheduler.get(resumed.request_id)
    assert res_live is not None
    scheduler._roster.preempt(res_live, now=clock())
    assert list(scheduler._roster.preempted) == [resumed.request_id]
    assert set(scheduler._running_decode) == {decoding.request_id}

    # Next step mixes "dec" (1 decode row) with resuming "res" (prefill rows).
    mixed = scheduler.schedule()
    assert mixed is not None
    assert mixed.mode is ForwardMode.PREFILL
    assert mixed.request_ids == (decoding.request_id, resumed.request_id)
    assert set(scheduler._running_decode) == {decoding.request_id}
    assert set(scheduler._running_prefill) == {resumed.request_id}

    scheduler.update(runner.execute(mixed))
    assert set(scheduler._running_decode) == {decoding.request_id, resumed.request_id}
    assert not scheduler._running_prefill
    kv.check_integrity()


@pytest.mark.unit
def test_scheduler_run_ahead_uses_request_id_set_across_two_flights() -> None:
    kv = make_kv(num_blocks=16, max_requests=4, max_blocks=8)
    clock = _Clock()
    scheduler = Scheduler(SchedulerConfig(max_running=2, max_tokens_per_step=16), kv, clock=clock)
    runner = FakeRunner(kv)

    req_a = make_request("a", 4, max_tokens=6)
    req_b = make_request("b", 4, max_tokens=6)
    scheduler.add_request(req_a)
    scheduler.add_request(req_b)

    prefill = scheduler.schedule()
    assert prefill is not None
    scheduler.update(runner.execute(prefill))

    first = scheduler.schedule()
    assert first is not None
    assert first.mode is ForwardMode.DECODE
    ahead = scheduler.run_ahead(lambda _: True)
    assert ahead is not None
    assert ahead.mode is ForwardMode.DECODE

    # Aborting while two flights are active marks the request via request_id_set
    # and defers KV release until the run-ahead flight finishes too.
    assert scheduler.abort(req_a.request_id)
    assert scheduler.get(req_a.request_id) is not None

    out1 = StepOutput(
        step_id=first.step_id,
        request_ids=first.request_ids,
        tokens=((20,), (21,)),
    )
    scheduler.update(out1)
    assert scheduler.get(req_a.request_id) is None
    assert scheduler.num_awaiting_release == 1
    assert set(scheduler._running_decode) == {req_b.request_id}

    out2 = StepOutput(
        step_id=ahead.step_id,
        request_ids=ahead.request_ids,
        tokens=((30,), (31,)),
    )
    scheduler.update(out2)
    assert scheduler.num_awaiting_release == 0
    assert set(scheduler._running_decode) == {req_b.request_id}
    kv.check_integrity()
