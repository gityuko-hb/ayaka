"""A plan reserves resources, so never call another planner once a step is found."""

from unittest.mock import Mock

import pytest

from ayaka.core.types import RequestId
from ayaka.scheduler.composer import StepComposer
from ayaka.scheduler.step import StepInput

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("ready", "streak", "mixed_available", "first_choice", "fallback"),
    [
        (False, 3, True, "prefill", "decode"),
        (True, 1, False, "prefill", "decode"),
        (True, 2, False, "decode", "prefill"),
        (True, 2, True, "mixed", "decode"),
        (True, 1, True, "mixed", "prefill"),
    ],
)
@pytest.mark.parametrize("first_succeeds", [True, False])
def test_first_success_ends_planning(
    ready: bool,
    streak: int,
    mixed_available: bool,
    first_choice: str,
    fallback: str,
    first_succeeds: bool,
) -> None:
    calls = Mock()
    planned = Mock(spec=StepInput)
    getattr(calls, first_choice).return_value = planned if first_succeeds else None
    getattr(calls, fallback).return_value = planned
    lookahead = {RequestId("request"): 0}
    step = StepComposer(2).compose(
        decode_ready=ready,
        prefill_streak=streak,
        lookahead=lookahead,
        mixed=calls.mixed if mixed_available else None,
        prefill=calls.prefill,
        decode=calls.decode,
    )
    assert step is planned
    expected = [first_choice] if first_succeeds else [first_choice, fallback]
    assert [entry[0] for entry in calls.mock_calls] == expected
    if "decode" in expected:
        calls.decode.assert_called_once_with(lookahead)


def test_failed_mixed_prefill_preserves_decode_reservations() -> None:
    from ayaka.configs.scheduler import SchedulerConfig
    from ayaka.core.types import ForwardMode
    from ayaka.scheduler.scheduler import Scheduler
    from fake_runner import FakeRunner, make_kv, make_request, rid

    # A single usable page has room for the pending token but no second prompt.
    kv = make_kv(2, max_requests=2)
    scheduler = Scheduler(SchedulerConfig(max_tokens_per_step=8, mixed_batches=True), kv)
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
    assert scheduler._prefill_streak == 0
    scheduler.update(runner.execute(step))
    kv.check_integrity()
    next_step = scheduler.schedule()
    assert next_step is not None
    assert next_step.request_ids == (rid("b"),)
    scheduler.update(runner.execute(next_step))
    kv.check_integrity()
