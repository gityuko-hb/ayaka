"""Check request submission against both the Python contract and optional binding."""

from unittest.mock import Mock

import numpy as np
import pytest

from ayaka.scheduler.backend import NativeSchedulerAdapter


@pytest.mark.unit
def test_arrival_precedes_deadline_and_abort_takes_only_the_identifier() -> None:
    core = Mock(has_unfinished=False)
    adapter = NativeSchedulerAdapter(core)
    adapter.add_request("chat", [3, 4], max_tokens=1, priority=2, arrival_us=9, deadline_us=20)
    name, tokens, *options = core.add_request.call_args.args
    assert name == "chat"
    assert options == [1, 2, 9, 20]
    assert tokens.dtype == np.uint32
    assert tokens.flags.c_contiguous
    np.testing.assert_array_equal(tokens, [3, 4])
    assert adapter.has_unfinished is False
    adapter.abort("chat")
    core.abort.assert_called_once_with("chat")


@pytest.mark.unit
@pytest.mark.parametrize("token", [-1, 2**32])
def test_invalid_token_never_reaches_the_core(token: int) -> None:
    core = Mock()
    with pytest.raises(ValueError, match="token"):
        NativeSchedulerAdapter(core).add_request("chat", [token], max_tokens=1)
    core.add_request.assert_not_called()


@pytest.mark.integration
def test_compiled_admission_schedule_completion_and_cancel() -> None:
    native = pytest.importorskip(
        "ayaka_native", reason="requires the separately built Rust scheduler"
    )
    core = native.NativeSchedulerCore([33], 4, 2, 8, 4, 32)
    adapter = NativeSchedulerAdapter(core)
    adapter.add_request("chat", [3, 4], max_tokens=1)
    assert adapter.has_unfinished is True
    plan = core.schedule_step(0)
    assert plan.mode == "PREFILL"
    events = core.update_step(plan.step_id, [[12]], 1)
    assert events[0].request_id == "chat"
    assert events[0].token_ids == [12]
    assert adapter.has_unfinished is False
    adapter.add_request("cancel", [4], max_tokens=1, arrival_us=2)
    assert adapter.abort("cancel")
    assert not adapter.has_unfinished


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "bits"), [("priority", 32), ("arrival_us", 64), ("deadline_us", 64)]
)
def test_native_signed_integer_bounds(name: str, bits: int) -> None:
    core = Mock()
    adapter = NativeSchedulerAdapter(core)
    bound = 1 << (bits - 1)
    for value in (-bound - 1, bound):
        with pytest.raises(ValueError, match=name):
            adapter.add_request("r", [1], max_tokens=1, **{name: value})
    core.add_request.assert_not_called()
    for value in (-bound, bound - 1):
        adapter.add_request("r", [1], max_tokens=1, **{name: value})
    assert core.add_request.call_count == 2


@pytest.mark.integration
def test_expired_before_first_schedule_is_not_run() -> None:
    native = pytest.importorskip(
        "ayaka_native", reason="requires the separately built Rust scheduler"
    )
    core = native.NativeSchedulerCore([33], 4, 2, 8, 4, 32)
    adapter = NativeSchedulerAdapter(core)
    adapter.add_request("expired", [4], max_tokens=1, arrival_us=1, deadline_us=3)
    assert core.schedule_step(4) is None
    assert not adapter.has_unfinished

    # The binding drains pending events only when a real step completes.
    adapter.add_request("live", [5], max_tokens=1, arrival_us=5)
    plan = core.schedule_step(5)
    assert [entry.request_id for entry in plan.entries] == ["live"]
    events = core.update_step(plan.step_id, [[12]], 6)
    assert [e.finish_reason for e in events if e.request_id == "expired"] == ["TIMEOUT"]
    assert [e.token_ids for e in events if e.request_id == "live"] == [[12]]
    assert not adapter.has_unfinished


@pytest.mark.unit
def test_explicit_abort_reason_and_arrival_alias() -> None:
    core = Mock()
    adapter = NativeSchedulerAdapter(core)
    adapter.add_request("r", [1], max_tokens=2, now_us=10, deadline_us=13)
    assert core.add_request.call_args.args[-2:] == (10, 13)
    adapter.abort("r", "TIMEOUT")
    core.abort_with_reason.assert_called_once_with("r", "timeout")
    with pytest.raises(ValueError, match="arrival"):
        adapter.add_request("bad", [1], max_tokens=1, now_us=8, arrival_us=9)
    assert core.add_request.call_count == 1
