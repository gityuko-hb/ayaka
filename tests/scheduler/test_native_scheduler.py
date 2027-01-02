"""Parity tests for the compiled bridge, including failed and replayed steps."""

from __future__ import annotations

import random
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import EngineError, ErrorInfo, InvalidRequestError, UnsupportedFeatureError
from ayaka.core.multimodal import ImageInput, ImageSpan
from ayaka.core.outputs import TokenLogprob
from ayaka.core.types import FinishReason, ForwardMode, RequestId
from ayaka.scheduler.native import NativeScheduler
from ayaka.scheduler.scheduler import Scheduler
from ayaka.scheduler.slo_admission import PrefillWork
from ayaka.scheduler.step import StepInput, StepOutput
from fake_runner import make_kv, make_request

if TYPE_CHECKING:
    from pathlib import Path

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


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("blocked", [False, True])
def test_native_deadline_survives_sibling_deferral(*, blocked: bool, own: bool) -> None:
    now = 1.0
    sched = NativeScheduler(SchedulerConfig(), make_kv(33), clock=lambda: now)
    parent = make_request("parent", 4)
    if blocked:
        sched.add_request(parent)
    child = make_request("child", 4)
    deadline = None if own else 2.0
    if own:
        child = replace(child, timeout_s=1.0)
    sched.add_request(child, deadline=deadline, blocked_on=parent.request_id if blocked else None)
    now = 3.0
    if blocked:
        assert sched.abort(parent.request_id)
    assert sched.schedule() is None
    events = [ev for ev in sched.take_events() if ev.request_id == child.request_id]
    assert len(events) == 1
    assert events[0].finish_reason is FinishReason.TIMEOUT
    assert not sched.has_unfinished


def test_native_engine_rejects_pool_changes_before_admitting_work(tmp_path: Path) -> None:
    from ayaka.engine.build import build_engine
    from tiny_model import tiny_engine_config, tiny_tokenizer, write_tiny_gpt2

    checkpoint = write_tiny_gpt2(tmp_path)
    config = tiny_engine_config(checkpoint.directory, backend="rust")
    engine = build_engine(config, tokenizer=tiny_tokenizer())
    try:
        assert isinstance(engine.scheduler, NativeScheduler)
        before = engine.kv.stats()
        for pin in (False, True):
            with pytest.raises(UnsupportedFeatureError, match="prewarm"):
                engine.prewarm([1] * 16, pin=pin)
        with pytest.raises(UnsupportedFeatureError, match="resize_kv_pool"):
            engine.resize_kv_pool(10)
        assert engine.kv.stats() == before
        assert not engine.scheduler.has_unfinished
    finally:
        engine.shutdown()


def test_native_ledger_owns_the_pool_and_prefix_counts() -> None:
    kv = make_kv(33, prefix=True)
    sched = NativeScheduler(SchedulerConfig(), kv)
    request = make_request("a", 13, max_tokens=1)
    sched.add_request(request)
    step = sched.schedule()
    assert step
    assert kv.free_blocks == 28
    assert kv.stats().num_requests == 1
    with pytest.raises(UnsupportedFeatureError, match="resize"):
        kv.resize((3,))
    assert kv.usable_counts == (32,)
    kv.check_integrity()
    sched.update(StepOutput(step_id=step.step_id, request_ids=step.request_ids, tokens=((21,),)))
    assert kv.free_counts == (32,)
    assert kv.cached_prefix_blocks(request.prompt_token_ids[:12]) == 3
    with pytest.raises(UnsupportedFeatureError, match="pin_prefix"):
        kv.pin_prefix(request.prompt_token_ids)
    kv.check_integrity()


def test_oom_fails_the_whole_batch_without_retry() -> None:
    sched = scheduler()
    for name in ("a", "b"):
        sched.add_request(make_request(name, 4))
    step = sched.schedule()
    assert step
    assert len(step.request_ids) == 2
    error = ErrorInfo(code="out_of_memory", message="test")
    assert not sched.recover_from_oom(error)
    assert {e.request_id: e.error for e in sched.take_events()} == {"a": error, "b": error}
    assert not sched.has_unfinished


@pytest.mark.parametrize("ahead", [True, False])
def test_table_validation_precedes_flight_creation(
    ahead: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    kv = make_kv(groups=2)
    sched = NativeScheduler(SchedulerConfig(max_running=2), kv)
    sched.add_request(make_request("a", 4))
    if ahead:
        step = sched.schedule()
        assert step
        sched.update(
            StepOutput(step_id=step.step_id, request_ids=step.request_ids, tokens=((21,),))
        )
        assert sched.schedule()

    def plan() -> StepInput | None:
        return sched.run_ahead(lambda _: True) if ahead else sched.schedule()

    rows = kv.table.rows
    before = kv.stats()
    for bad in (rows.reshape(4, 2, 16), np.asfortranarray(rows), rows[:, :, ::-1]):
        with monkeypatch.context() as patch:
            patch.setattr(sched, "_table_rows", bad)
            with pytest.raises(ValueError, match="table_out"):
                plan()
        assert kv.stats() == before
    assert plan()
    assert all(group.any() for group in rows)


def _answer(step: StepInput) -> StepOutput:
    tokens: list[tuple[int, ...]] = []
    for i, rid in enumerate(step.request_ids):
        base = sum(map(ord, rid))
        pos = step.start_positions[i] + step.rows_per_request[i] - 1
        token = 999 if (pos * 7 + base) % 13 == 0 else 100 + (base * 31 + pos * 17) % 400
        tokens.append((token,) if step.need_logits[i] else ())
    return StepOutput(step_id=step.step_id, request_ids=step.request_ids, tokens=tuple(tokens))


def _trace(
    cls: type[Scheduler] | type[NativeScheduler], seed: int, blocks: int, budget: int, ahead: bool
) -> list[object]:
    """Replay the same arrivals, aborts and sampled tokens on both schedulers."""
    rng = random.Random(seed)  # noqa: S311 - deterministic scheduling test
    kv = make_kv(blocks)
    sched = cls(SchedulerConfig(max_tokens_per_step=budget), kv, eos_token_ids=(999,))
    live: list[RequestId] = []
    trace: list[object] = []
    count = 0
    for _ in range(60):
        if rng.random() < 0.35 and count < 12:
            count += 1
            req = make_request(f"r{count}", rng.randint(1, 30), max_tokens=rng.randint(1, 20))
            sched.add_request(req)
            live.append(req.request_id)
        if live and rng.random() < 0.06:
            trace.append(sched.abort(rng.choice(live)))
        step = sched.schedule()
        later = (
            sched.run_ahead(lambda _: True)
            if ahead and step and step.mode is ForwardMode.DECODE
            else None
        )
        for flight in (step, later):
            if flight:
                trace.append(
                    (
                        flight.mode,
                        flight.request_ids,
                        flight.rows_per_request,
                        flight.start_positions,
                        flight.tokens,
                    )
                )
                sched.update(_answer(flight))
            trace.append(
                [(e.request_id, e.token_ids, e.finish_reason) for e in sched.take_events()]
            )
        trace.append(kv.free_blocks)
        live = [rid for rid in live if sched.get(rid) is not None]
    return trace


@pytest.mark.parametrize(
    ("seed", "blocks", "budget", "ahead"),
    [(7, 14, 8, True), (136, 14, 8, True), (45, 14, 5, True), (16, 12, 6, False), (1, 20, 3, True)],
)
def test_seeded_scheduler_parity(seed: int, blocks: int, budget: int, ahead: bool) -> None:
    assert _trace(NativeScheduler, seed, blocks, budget, ahead) == _trace(
        Scheduler, seed, blocks, budget, ahead
    )


def test_native_mixed_budget_tbt_slo_and_observe_step_parity() -> None:
    cfg = SchedulerConfig(
        max_tokens_per_step=64,
        step_composer="mixed_budget",
        tpot_slo_ms=50.0,
        backend="rust",
    )
    py_sched = Scheduler(cfg, make_kv(64), eos_token_ids=(999,))
    rs_sched = NativeScheduler(cfg, make_kv(64), eos_token_ids=(999,))

    for sched in (py_sched, rs_sched):
        # First request with very tight per-request tbt_slo_ms (4ms < base_decode 5ms).
        sched.add_request(replace(make_request("tight", 8, max_tokens=4), tbt_slo_ms=4.0))
        s1 = sched.schedule()
        assert s1 is not None
        assert s1.mode is ForwardMode.PREFILL
        sched.update(StepOutput(step_id=s1.step_id, request_ids=s1.request_ids, tokens=((42,),)))
        sched.take_events()

        # Enqueue a waiting prefill: tight tbt_slo_ms forces pure DECODE (zero mixed chunk).
        sched.add_request(make_request("waiter", 16, max_tokens=2))
        s2 = sched.schedule()
        assert s2 is not None
        assert s2.mode is ForwardMode.DECODE
        assert s2.request_ids == (RequestId("tight"),)
        sched.update(StepOutput(step_id=s2.step_id, request_ids=s2.request_ids, tokens=((999,),)))
        sched.take_events()

        # Feed slow decode + slow prefill observations so headroom shrinks below 32 tokens.
        for _ in range(15):
            sched.observe_step(decode_batch=1, prefill_tokens=0, step_ms=48.0)
            sched.observe_step(decode_batch=0, prefill_tokens=10, step_ms=5.0)

    # Both schedulers must adapt identically and stay within the tightened mixed budget (< 32 rows).
    s4_results: list[StepInput] = []
    for sched in (py_sched, rs_sched):
        s3 = sched.schedule()
        assert s3 is not None
        assert s3.mode is ForwardMode.PREFILL
        sched.update(StepOutput(step_id=s3.step_id, request_ids=s3.request_ids, tokens=((43,),)))
        sched.take_events()
        sched.add_request(make_request("waiter2", 32, max_tokens=1))
        s4 = sched.schedule()
        assert s4 is not None
        assert s4.mode is ForwardMode.MIXED
        assert s4.rows_per_request[0] < 32
        s4_results.append(s4)
    assert s4_results[0].rows_per_request == s4_results[1].rows_per_request


def test_native_slo_slack_orders_by_ttft_target_and_measured_prefill() -> None:
    cfg = SchedulerConfig(policy="slo_slack", max_tokens_per_step=4, max_running=1, backend="rust")
    py_sched = Scheduler(cfg, make_kv(64), clock=lambda: 0.0)
    rs_sched = NativeScheduler(cfg, make_kv(64), clock=lambda: 0.0)

    for sched in (py_sched, rs_sched):
        for _ in range(4):
            sched.latency.observe_prefill(PrefillWork.between(0, 100), 1.0)  # 10 ms/tok
        # long_tight: 300ms target - 160ms prefill = 140ms slack -> MUST go first!
        # short_loose: 250ms target - 40ms prefill = 210ms slack -> second!
        # untimed: no target -> third!
        sched.add_request(make_request("untimed", 4, max_tokens=1))
        sched.add_request(replace(make_request("short_loose", 4, max_tokens=1), ttft_slo_ms=250.0))
        sched.add_request(replace(make_request("long_tight", 16, max_tokens=1), ttft_slo_ms=300.0))

    py_order: list[str] = []
    rs_order: list[str] = []
    for sched, order in ((py_sched, py_order), (rs_sched, rs_order)):
        while sched.has_unfinished:
            step = sched.schedule()
            assert step is not None
            if step.request_ids[0] not in order:
                order.append(str(step.request_ids[0]))
            sched.update(
                StepOutput(
                    step_id=step.step_id,
                    request_ids=step.request_ids,
                    tokens=tuple((42,) if emit else () for emit in step.need_logits),
                )
            )
            sched.take_events()

    assert rs_order == ["long_tight", "short_loose", "untimed"]
    assert rs_order == py_order


def test_native_preemption_updates_admission_gate_backlog() -> None:
    cfg = SchedulerConfig(
        slo_admission=True,
        max_tokens_per_step=4,
        max_running=2,
        backend="rust",
    )
    sched = NativeScheduler(cfg, make_kv(5), eos_token_ids=(999,))
    gate = sched._gate  # pyright: ignore[reportPrivateUsage]
    assert gate is not None

    sched.add_request(make_request("a", 4, max_tokens=12))
    sched.add_request(make_request("b", 4, max_tokens=12))
    saw_preemption_backlog = False
    for _ in range(30):
        step = sched.schedule()
        if step is None:
            break
        if sched.num_preempted > 0:
            assert gate.backlog.started.tokens > 0
            saw_preemption_backlog = True
            break
        sched.update(
            StepOutput(
                step_id=step.step_id,
                request_ids=step.request_ids,
                tokens=tuple((44,) if emit else () for emit in step.need_logits),
            )
        )
        sched.take_events()

    assert saw_preemption_backlog
