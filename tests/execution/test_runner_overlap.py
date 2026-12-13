"""Unit tests for ModelRunner launch/resolve async overlap and token chaining."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.params import SamplingParams
from ayaka.core.request import TokenizedRequest
from ayaka.core.types import ForwardMode, RequestId
from ayaka.scheduler.composer import MixedBudgetComposer, StepComposer
from ayaka.scheduler.scheduler import Scheduler

torch: Any = pytest.importorskip("torch")

from ayaka.execution.runner import ModelRunner  # noqa: E402
from tiny_model import (  # noqa: E402
    MAX_POSITIONS,
    build_tiny_stack,
    greedy_reference,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.core.types import TokenId
    from ayaka.execution.async_overlap import PendingStep

pytestmark = pytest.mark.unit


def _prompt(seed: int, length: int) -> list[int]:
    generator = torch.Generator().manual_seed(seed)
    return [int(t) for t in torch.randint(32, 127, (length,), generator=generator)]


def _make_overlap_pair(
    *,
    max_in_flight: int,
    composer: str = "strict_split",
    max_tokens_per_step: int = 16,
    block_size: int = 4,
    eos_token_ids: Sequence[int] = (),
) -> tuple[Any, Scheduler, ModelRunner]:
    stack = build_tiny_stack(
        num_blocks=129,
        max_running=4,
        max_tokens_per_step=max_tokens_per_step,
        block_size=block_size,
        eos_token_ids=eos_token_ids,
    )
    cfg = SchedulerConfig(
        max_running=4,
        max_tokens_per_step=max_tokens_per_step,
        max_in_flight=max_in_flight,
    )
    step_composer: StepComposer | None = (
        MixedBudgetComposer() if composer == "mixed_budget" else None
    )
    scheduler = Scheduler(
        cfg,
        stack.kv,
        max_model_len=MAX_POSITIONS,
        eos_token_ids=eos_token_ids,
        composer=step_composer,
    )
    runner = ModelRunner(
        stack.model,
        [stack.pool],
        stack.kv.table,
        max_rows=ModelRunner.required_rows(
            token_budget=scheduler.token_budget,
            max_running=4,
            lookahead=0,
        ),
        device="cpu",
        eos_token_ids=eos_token_ids,
        max_in_flight=max_in_flight,
    )
    return stack, scheduler, runner


def _run_pipelined(
    scheduler: Scheduler,
    runner: ModelRunner,
    *,
    max_cycles: int = 600,
) -> tuple[dict[str, list[TokenId]], int]:
    """Drive scheduler + runner.launch/resolve using a sliding-window FIFO up to max_in_flight."""
    emitted: dict[str, list[TokenId]] = {}
    pending: deque[PendingStep] = deque()
    peak_in_flight = 0

    for _ in range(max_cycles):
        while len(pending) < scheduler.max_in_flight:
            step = scheduler.schedule()
            for event in scheduler.take_events():
                emitted.setdefault(event.request_id, []).extend(event.token_ids)
            if step is None:
                break
            pending.append(runner.launch_step(step))
            peak_in_flight = max(peak_in_flight, len(pending))
        if not pending:
            return emitted, peak_in_flight
        oldest = pending.popleft()
        assert oldest.is_ready()
        scheduler.update(runner.resolve(oldest))
        for event in scheduler.take_events():
            emitted.setdefault(event.request_id, []).extend(event.token_ids)
    raise AssertionError("pipelined loop did not finish")


@pytest.mark.parametrize("max_in_flight", [1, 2, 3, 4])
def test_launch_resolve_single_request_greedy_parity(max_in_flight: int) -> None:
    stack, scheduler, runner = _make_overlap_pair(max_in_flight=max_in_flight, block_size=4)
    prompt = _prompt(11, 7)
    scheduler.add_request(
        TokenizedRequest(
            request_id=RequestId("r1"),
            prompt_token_ids=tuple(prompt),
            sampling=SamplingParams(temperature=0.0, max_tokens=14),
        )
    )

    emitted, peak = _run_pipelined(scheduler, runner)
    expected = greedy_reference(stack.state, stack.config, prompt, 14)

    assert emitted["r1"] == expected
    assert peak == min(max_in_flight, 14)
    assert scheduler.num_in_flight == 0
    assert scheduler.num_awaiting_release == 0
    assert stack.kv.stats().num_requests == 0
    stack.kv.check_integrity()


@pytest.mark.parametrize("max_in_flight", [1, 2, 3])
@pytest.mark.parametrize("composer", ["strict_split", "mixed_budget"])
def test_launch_resolve_multi_request_eos_and_mixed_parity(
    max_in_flight: int, composer: str
) -> None:
    # Discover token #4 of prompt 2 so we can use it as an early EOS stop token.
    probe = build_tiny_stack(block_size=4)
    p1 = _prompt(21, 9)
    p2 = _prompt(22, 6)
    p3 = _prompt(23, 11)
    ref1 = greedy_reference(probe.state, probe.config, p1, 12)
    ref2 = greedy_reference(probe.state, probe.config, p2, 10)
    ref3 = greedy_reference(probe.state, probe.config, p3, 8)
    early_stop = ref2[3]

    stack, scheduler, runner = _make_overlap_pair(
        max_in_flight=max_in_flight,
        composer=composer,
        max_tokens_per_step=12,
        block_size=4,
    )
    scheduler.add_request(
        TokenizedRequest(
            request_id=RequestId("a"),
            prompt_token_ids=tuple(p1),
            sampling=SamplingParams(temperature=0.0, max_tokens=12),
        )
    )
    scheduler.add_request(
        TokenizedRequest(
            request_id=RequestId("b"),
            prompt_token_ids=tuple(p2),
            sampling=SamplingParams(
                temperature=0.0, max_tokens=10, stop_token_ids=frozenset({early_stop})
            ),
        )
    )
    scheduler.add_request(
        TokenizedRequest(
            request_id=RequestId("c"),
            prompt_token_ids=tuple(p3),
            sampling=SamplingParams(temperature=0.0, max_tokens=8),
        )
    )

    emitted, _ = _run_pipelined(scheduler, runner)

    assert emitted["a"] == ref1
    assert emitted["b"] == ref2[:4]
    assert emitted["c"] == ref3
    assert scheduler.num_awaiting_release == 0
    assert stack.kv.stats().num_requests == 0
    stack.kv.check_integrity()


@pytest.mark.parametrize("max_in_flight", [2, 3])
def test_launch_resolve_seeded_sampling_matches_sync_execute(max_in_flight: int) -> None:
    prompt = _prompt(33, 8)
    params = SamplingParams(temperature=0.8, top_p=0.9, max_tokens=10, seed=12345)

    _, sync_sched, sync_runner = _make_overlap_pair(max_in_flight=1)
    sync_sched.add_request(
        TokenizedRequest(request_id=RequestId("s"), prompt_token_ids=tuple(prompt), sampling=params)
    )
    sync_out: list[TokenId] = []
    while (step := sync_sched.schedule()) is not None:
        sync_sched.update(sync_runner.execute(step))
        for ev in sync_sched.take_events():
            sync_out.extend(ev.token_ids)

    ov_stack, ov_sched, ov_runner = _make_overlap_pair(max_in_flight=max_in_flight)
    ov_sched.add_request(
        TokenizedRequest(request_id=RequestId("s"), prompt_token_ids=tuple(prompt), sampling=params)
    )
    ov_emitted, peak = _run_pipelined(ov_sched, ov_runner)

    assert peak == max_in_flight
    assert ov_emitted["s"] == sync_out
    ov_stack.kv.check_integrity()


def test_can_overlap_and_barrier_detection() -> None:
    _, scheduler, runner = _make_overlap_pair(max_in_flight=2, eos_token_ids=(1,))
    prompt = _prompt(41, 5)

    req_plain = TokenizedRequest(
        request_id=RequestId("plain"),
        prompt_token_ids=tuple(prompt),
        sampling=SamplingParams(temperature=0.0, max_tokens=4),
    )
    scheduler.add_request(req_plain)
    step_prefill = scheduler.schedule()
    assert step_prefill is not None
    assert not runner.has_overlap_barrier()
    assert runner.can_overlap(step_prefill)
    scheduler.update(runner.execute(step_prefill))

    step_decode = scheduler.schedule()
    assert step_decode is not None
    assert step_decode.mode is ForwardMode.DECODE
    assert runner.can_overlap(step_decode)

    # Admitting a request with repetition penalty activates the overlap barrier.
    pen_params = SamplingParams(temperature=0.0, max_tokens=4, repetition_penalty=1.2)
    runner.penalties.admit(RequestId("pen"), prompt, pen_params)
    assert runner.has_overlap_barrier()
    assert not runner.can_overlap(step_decode)
    runner.penalties.drop(RequestId("pen"))
    assert not runner.has_overlap_barrier()
    assert runner.can_overlap(step_decode)
    scheduler.update(runner.execute(step_decode))

    # A request asking for logprobs requires logit controls and cannot overlap.
    req_lp = TokenizedRequest(
        request_id=RequestId("lp"),
        prompt_token_ids=tuple(prompt),
        sampling=SamplingParams(temperature=0.0, max_tokens=2, logprobs=2),
    )
    scheduler.add_request(req_lp)
    step_lp = scheduler.schedule()
    assert step_lp is not None
    assert not runner.can_overlap(step_lp)
    scheduler.update(runner.execute(step_lp))
