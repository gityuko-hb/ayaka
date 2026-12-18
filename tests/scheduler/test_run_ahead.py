"""``Scheduler.run_ahead``: planning a decode step before the answer of the one in flight.

The answers here are written by hand, so each test controls which token a step samples and
checks what the scheduler did with the placeholder it planned with.
"""

from __future__ import annotations

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import BackendError, EngineError
from ayaka.core.types import FinishReason, ForwardMode
from ayaka.scheduler.scheduler import Scheduler
from ayaka.scheduler.step import StepInput, StepOutput, placeholder_row, placeholder_token
from fake_runner import make_kv, make_request, rid

pytestmark = pytest.mark.unit


def _scheduler() -> Scheduler:
    kv = make_kv(33, max_requests=4, max_blocks=16)
    return Scheduler(SchedulerConfig(max_tokens_per_step=2048), kv, eos_token_ids=(2,))


def _answer(step: StepInput, *tokens: int) -> StepOutput:
    return StepOutput(
        step_id=step.step_id,
        request_ids=step.request_ids,
        tokens=tuple((token,) for token in tokens),
    )


def _decoding(scheduler: Scheduler, *names: str, max_tokens: int = 8) -> StepInput:
    """Prefill the requests and return their first decode step, in flight."""
    for name in names:
        scheduler.add_request(make_request(name, 5, max_tokens=max_tokens))
    prefill = scheduler.schedule()
    assert prefill is not None
    assert prefill.mode is ForwardMode.PREFILL
    scheduler.update(_answer(prefill, *(10 + i for i in range(len(names)))))
    decode = scheduler.schedule()
    assert decode is not None
    assert decode.mode is ForwardMode.DECODE
    return decode


def test_the_next_step_takes_placeholders_and_the_answer_puts_the_tokens_back() -> None:
    scheduler = _scheduler()
    first = _decoding(scheduler, "a", "b")

    ahead = scheduler.run_ahead(lambda _: True)

    assert ahead is not None
    assert ahead.mode is ForwardMode.DECODE
    assert ahead.tokens == ((placeholder_token(0),), (placeholder_token(1),))
    assert [placeholder_row(known[0]) for known in ahead.tokens] == [0, 1]
    assert ahead.start_positions == tuple(p + 1 for p in first.start_positions)
    scheduler.update(_answer(first, 20, 21))
    request = scheduler.get(rid("a"))
    assert request is not None
    assert request.output == [10, 20]
    assert request.pending == 20
    scheduler.update(_answer(ahead, 30, 31))
    assert request.output == [10, 20, 30]
    assert not scheduler.in_flight


def test_a_request_that_meets_a_stop_token_drops_its_planned_ahead_token() -> None:
    scheduler = _scheduler()
    free = scheduler._kv.free_counts  # pyright: ignore[reportPrivateUsage]  # KV accounting
    first = _decoding(scheduler, "a", "b")
    ahead = scheduler.run_ahead(lambda _: True)
    assert ahead is not None

    scheduler.update(_answer(first, 2, 21))  # 2 is the EOS: "a" ends here

    events = {event.request_id: event for event in scheduler.take_events()}
    assert events[rid("a")].finish_reason is FinishReason.STOP
    assert scheduler.num_awaiting_release == 1  # the step planned ahead still uses its KV
    scheduler.update(_answer(ahead, 99, 31))
    assert all(event.request_id != rid("a") for event in scheduler.take_events())
    assert scheduler.num_awaiting_release == 0
    scheduler.abort(rid("b"))
    assert scheduler._kv.free_counts == free  # pyright: ignore[reportPrivateUsage]


def test_a_request_at_its_last_token_is_not_planned_ahead() -> None:
    scheduler = _scheduler()
    first = _decoding(scheduler, "short", max_tokens=2)

    assert scheduler.run_ahead(lambda _: True) is None
    request = scheduler.get(rid("short"))
    assert request is not None
    assert request.output == [10]  # nothing changed
    scheduler.update(_answer(first, 20))
    assert [event.finish_reason for event in scheduler.take_events()][-1] is FinishReason.LENGTH


def test_nothing_is_planned_ahead_while_a_request_waits_or_one_may_not_run() -> None:
    scheduler = _scheduler()
    _decoding(scheduler, "a")
    assert scheduler.run_ahead(lambda request_id: request_id != rid("a")) is None
    scheduler.add_request(make_request("waiting", 5))

    assert scheduler.run_ahead(lambda _: True) is None


def test_retreat_puts_the_requests_back_for_an_error_answer() -> None:
    scheduler = _scheduler()
    first = _decoding(scheduler, "a")
    request = scheduler.get(rid("a"))
    assert request is not None
    before = (list(request.output), request.pending, request.computed)
    ahead = scheduler.run_ahead(lambda _: True)
    assert ahead is not None
    failed = StepOutput(
        step_id=first.step_id,
        request_ids=first.request_ids,
        error=BackendError("boom").to_info(),
    )

    with pytest.raises(EngineError, match="retreat"):
        scheduler.update(failed)
    scheduler.drop_ahead(ahead.step_id)
    scheduler.retreat()

    assert (list(request.output), request.pending, request.computed) == before
    scheduler.update(failed)
    assert request.finish_reason is FinishReason.ERROR


def test_only_the_step_planned_ahead_can_be_dropped() -> None:
    scheduler = _scheduler()
    first = _decoding(scheduler, "a")

    with pytest.raises(EngineError, match="not a step planned ahead"):
        scheduler.drop_ahead(first.step_id)


def test_recover_from_oom_releases_requests_finished_in_the_prior_step() -> None:
    """An OOM on the run-ahead step must still release KV held for requests ended in Step N."""
    from ayaka.core.errors import OutOfMemoryError

    scheduler = _scheduler()
    free = scheduler._kv.free_counts  # pyright: ignore[reportPrivateUsage]
    first = _decoding(scheduler, "a", "b")
    ahead = scheduler.run_ahead(lambda _: True)
    assert ahead is not None

    scheduler.update(_answer(first, 2, 21))  # "a" hits EOS, stays awaiting while ahead is in flight
    assert scheduler.num_awaiting_release == 1

    recovered = scheduler.recover_from_oom(OutOfMemoryError("step OOM").to_info())
    assert recovered is True
    assert scheduler.num_awaiting_release == 0
    scheduler.abort(rid("b"))
    assert scheduler._kv.free_counts == free  # pyright: ignore[reportPrivateUsage]


def test_must_drop_newer_step_before_undoing_its_inputs() -> None:
    scheduler = _scheduler()
    first = _decoding(scheduler, "a")
    ahead = scheduler.run_ahead(lambda _: True)
    assert ahead is not None
    with pytest.raises(EngineError, match="drop"):
        scheduler.retreat()
    scheduler.drop_ahead(ahead.step_id)
    assert scheduler.run_ahead(lambda _: True) is None
    scheduler.retreat()
    scheduler.update(_answer(first, 20))
    request = scheduler.get(rid("a"))
    assert request is not None
    assert request.output == [10, 20]


def test_missing_later_placeholder_leaves_earlier_request_untouched() -> None:
    scheduler = _scheduler()
    first = _decoding(scheduler, "a", "b")
    ahead = scheduler.run_ahead(lambda _: True)
    assert ahead is not None
    scheduler.drop_ahead(ahead.step_id)
    earlier = scheduler.get(rid("a"))
    later = scheduler.get(rid("b"))
    assert earlier is not None
    assert later is not None
    before = (list(earlier.output), earlier.pending, earlier.computed)
    token = later.output.pop()
    with pytest.raises(EngineError, match="placeholder"):
        scheduler.retreat()
    assert (list(earlier.output), earlier.pending, earlier.computed) == before
    later.output.append(token)
    scheduler.retreat()
    scheduler.update(_answer(first, 20, 21))
    assert earlier.output == [10, 20]
    assert later.output == [11, 21]


def test_mismatched_last_kv_count_aborts_before_first_rollback() -> None:
    kv = make_kv(33, max_requests=4, max_blocks=16)
    scheduler = Scheduler(SchedulerConfig(max_tokens_per_step=2048), kv)
    first = _decoding(scheduler, "a", "b")
    ahead = scheduler.run_ahead(lambda _: True)
    assert ahead is not None
    scheduler.drop_ahead(ahead.step_id)
    earlier = scheduler.get(rid("a"))
    assert earlier is not None
    before = (list(earlier.output), earlier.pending, earlier.computed, kv.num_committed(rid("a")))
    kv.uncommit(rid("b"), 1)
    with pytest.raises(EngineError, match="committed KV"):
        scheduler.retreat()
    assert (
        list(earlier.output),
        earlier.pending,
        earlier.computed,
        kv.num_committed(rid("a")),
    ) == before
    kv.commit(rid("b"), 1)
    scheduler.retreat()
    scheduler.update(_answer(first, 20, 21))
    kv.check_integrity()
