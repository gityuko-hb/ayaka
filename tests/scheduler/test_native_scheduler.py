"""Parity tests for the compiled bridge, including failed and replayed steps."""

from dataclasses import replace

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import EngineError, ErrorInfo, InvalidRequestError
from ayaka.core.multimodal import ImageInput, ImageSpan
from ayaka.core.outputs import TokenLogprob
from ayaka.core.types import FinishReason, ForwardMode
from ayaka.scheduler.native import NativeScheduler
from ayaka.scheduler.step import StepOutput
from fake_runner import make_kv, make_request

pytestmark = pytest.mark.unit
pytest.importorskip("ayaka_native", reason="requires compiled Rust scheduler")


def scheduler(blocks: int = 33, budget: int = 128) -> NativeScheduler:
    return NativeScheduler(
        SchedulerConfig(max_tokens_per_step=budget), make_kv(blocks), eos_token_ids=(999,)
    )


@pytest.mark.parametrize(
    ("ignore", "minimum", "token", "limit", "expected"),
    [
        (True, 0, 42, 4, FinishReason.STOP),
        (False, 2, 42, 4, None),
        (False, 2, 999, 4, None),
        (False, 0, 42, 1, FinishReason.STOP),
        (True, 0, 999, 4, None),
    ],
)
def test_stop_precedence(
    ignore: bool, minimum: int, token: int, limit: int, expected: FinishReason | None
) -> None:
    sched = scheduler()
    sched.add_request(
        make_request(
            "a", 4, ignore_eos=ignore, min_tokens=minimum, max_tokens=limit, stop_token_ids=(42,)
        )
    )
    step = sched.schedule()
    assert step
    sched.update(StepOutput(step_id=step.step_id, request_ids=step.request_ids, tokens=((token,),)))
    assert sched.take_events()[0].finish_reason is expected
    stats = sched.take_stats()
    assert stats
    assert stats.num_finished == stats.num_settled == int(expected is not None)


@pytest.mark.parametrize("oom", [True, False])
@pytest.mark.parametrize("ahead", [True, False])
def test_failed_step_releases_every_block(oom: bool, ahead: bool) -> None:
    sched = scheduler()
    sched.add_request(make_request("a", 4))
    step = sched.schedule()
    assert step
    if ahead:
        sched.update(
            StepOutput(step_id=step.step_id, request_ids=step.request_ids, tokens=((13,),))
        )
        sched.take_events()
        step = sched.schedule()
        assert step
        later = sched.run_ahead(lambda _: True)
        assert later
        with pytest.raises(EngineError, match="drop"):
            sched.retreat()
        sched.drop_ahead(later.step_id)
        sched.retreat()
    err = ErrorInfo(code="out_of_memory" if oom else "backend_error", message="test")
    if oom:
        assert not sched.recover_from_oom(err)
    else:
        sched.update(StepOutput(step_id=step.step_id, request_ids=step.request_ids, error=err))
    assert not sched.has_unfinished
    assert not sched.in_flight
    assert not sched.num_in_flight
    assert [ev.error for ev in sched.take_events()] == [err]
    stats = sched.take_stats()
    assert stats
    assert stats.num_failed == stats.num_settled == 1
    assert stats.kv_free_blocks == (32,)
    sched.add_request(make_request("b", 4))
    assert sched.schedule()


def test_one_usable_block_and_prompt_scores() -> None:
    sched = scheduler(2)
    request = make_request("a", 4, max_tokens=1)
    sched.add_request(replace(request, sampling=replace(request.sampling, prompt_logprobs=1)))
    step = sched.schedule()
    assert step
    assert step.prompt_targets == (request.prompt_token_ids[1:],)
    scores = tuple(TokenLogprob(t, -0.5) for t in step.prompt_targets[0])
    sched.update(
        StepOutput(
            step_id=step.step_id,
            request_ids=step.request_ids,
            tokens=((13,),),
            prompt_logprobs=(scores,),
        )
    )
    assert sched.take_events()[0].prompt_logprobs == scores
    stats = sched.take_stats()
    assert stats
    assert stats.kv_free_blocks == (1,)


def test_preempted_prefill_replays_emitted_tokens() -> None:
    sched = scheduler(6)
    history = {}
    for name in ("a", "b"):
        request = make_request(name, 4, max_tokens=12)
        sched.add_request(request)
        history[request.request_id] = list(request.prompt_token_ids)
    replayed = False
    for _ in range(50):
        if not sched.has_unfinished:
            break
        step = sched.schedule()
        assert step
        for rid, start, tokens in zip(
            step.request_ids, step.start_positions, step.tokens, strict=True
        ):
            assert list(tokens) == history[rid][start : start + len(tokens)]
            replayed |= step.mode is ForwardMode.PREFILL and start + len(tokens) > 4
        sched.update(
            StepOutput(
                step_id=step.step_id,
                request_ids=step.request_ids,
                tokens=tuple((44,) if emit else () for emit in step.need_logits),
            )
        )
        for event in sched.take_events():
            history[event.request_id].extend(event.token_ids)
    assert replayed
    assert not sched.has_unfinished
    assert all(len(tokens) == 16 for tokens in history.values())


@pytest.mark.parametrize("cancel", [True, False])
def test_sibling_waits_for_last_chunk_or_abort(cancel: bool) -> None:
    sched = scheduler(budget=4)
    parent = make_request("a", 8, max_tokens=1)
    sched.add_request(parent)
    child = make_request("b", 4)
    sched.add_request(child, blocked_on=parent.request_id)
    if cancel:
        assert sched.abort(parent.request_id)
    else:
        for tokens in ((), (7,)):
            step = sched.schedule()
            assert step
            assert step.request_ids == (parent.request_id,)
            sched.update(
                StepOutput(step_id=step.step_id, request_ids=step.request_ids, tokens=(tokens,))
            )
    step = sched.schedule()
    assert step
    assert step.request_ids == (child.request_id,)


def test_image_request_cannot_be_silently_dropped() -> None:
    sched = scheduler()
    req = replace(
        make_request("a", 4),
        images=(ImageInput(bytes.fromhex("89504e470d0a1a0a")),),
        image_spans=(ImageSpan(0, 1, 1),),
    )
    with pytest.raises(InvalidRequestError, match="image"):
        sched.add_request(req)
    assert not sched.has_unfinished


class TestNativeScheduler:
    """End-to-end Rust NativeScheduler parity: prefill, decode, run_ahead, zero-copy table sync."""

    def test_sync_and_run_ahead(self) -> None:
        kv = make_kv(64, max_requests=8, max_blocks=16)
        sched = NativeScheduler(
            SchedulerConfig(mixed_batches=True, async_scheduling=True, backend="rust"),
            kv,
            max_model_len=256,
            eos_token_ids=(999,),
        )
        sched.add_request(make_request("r1", 20, max_tokens=4))
        s1 = sched.schedule()
        assert s1 is not None
        assert s1.mode is ForwardMode.PREFILL
        assert len(s1.table_updates) > 0
        assert int(kv.table.rows[0, s1.batch_rows[0], 0]) > 0
        sched.update(StepOutput(step_id=s1.step_id, request_ids=s1.request_ids, tokens=((42,),)))
        evs = sched.take_events()
        assert len(evs) == 1
        assert evs[0].token_ids == (42,)
        assert not evs[0].finished

        s2 = sched.schedule()
        assert s2 is not None
        assert s2.mode is ForwardMode.DECODE
        assert s2.tokens == ((42,),)
        s3 = sched.run_ahead(lambda _: True)
        assert s3 is not None
        assert s3.mode is ForwardMode.DECODE
        assert s3.tokens == ((-1,),)
        sched.update(StepOutput(step_id=s2.step_id, request_ids=s2.request_ids, tokens=((43,),)))
        assert sched.take_events()[0].token_ids == (43,)
        sched.update(StepOutput(step_id=s3.step_id, request_ids=s3.request_ids, tokens=((999,),)))
        e3 = sched.take_events()
        assert len(e3) == 1
        assert e3[0].finished
        assert e3[0].token_ids == (999,)
        assert not sched.has_unfinished


@pytest.mark.parametrize("blocked", [False, True])
def test_native_deadline_survives_sibling_deferral(*, blocked: bool) -> None:
    now = 1.0
    sched = NativeScheduler(SchedulerConfig(), make_kv(33), clock=lambda: now)
    parent = make_request("parent", 4)
    if blocked:
        sched.add_request(parent)
    child = make_request("child", 4)
    sched.add_request(child, deadline=2.0, blocked_on=parent.request_id if blocked else None)
    now = 3.0
    if blocked:
        assert sched.abort(parent.request_id)
    assert sched.schedule() is None
    events = [ev for ev in sched.take_events() if ev.request_id == child.request_id]
    assert len(events) == 1
    assert events[0].finish_reason is FinishReason.TIMEOUT
    assert not sched.has_unfinished
