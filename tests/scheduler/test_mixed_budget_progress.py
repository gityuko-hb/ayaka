"""``mixed_budget`` on a device with a real cost: gaps stay short and nobody is starved.

The costs are those of Qwen3-8B (bf16) on an NVIDIA L4. A step reads the weights, which is most of
a decode step, then the KV of every row it decodes, and computes its prompt tokens.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import OverloadedError
from ayaka.core.types import FinishReason, ForwardMode, RequestId
from ayaka.kvcache.state_slots import StateSlotPool
from ayaka.scheduler.composer import MixedBudgetComposer
from ayaka.scheduler.scheduler import Scheduler
from ayaka.scheduler.slo_admission import PrefillWork
from ayaka.scheduler.step_costs import StepMeter
from fake_runner import FakeRunner, make_kv, make_request

if TYPE_CHECKING:
    from collections.abc import Callable

    from ayaka.core.request import TokenizedRequest
    from ayaka.kvcache.manager import KVCacheManager
    from ayaka.scheduler.step import StepInput

pytestmark = pytest.mark.unit

CONTEXT_MS = 0.00058  # per token of KV a decode row reads
TOKEN_MS = 0.317


def _rows_ms(rows: int, *, shared: bool = False) -> float:
    """What a step takes for its rows: matrix kernels are chosen by their number."""
    if rows == 1:
        return 60.5
    if rows <= 8:
        return 65.3 if shared else 63.4
    return 67.4 if rows <= 16 else 73.0


SOLO_MS = _rows_ms(1) + 1000 * CONTEXT_MS


@dataclass
class _Device:
    """Runs a scheduler's steps on a clock that the costs above move."""

    scheduler: Scheduler
    now: float = 0.0
    hiccup: Callable[[int], float] = lambda _step: 0.0
    steps: list[StepInput] = field(default_factory=list)
    token_at: dict[RequestId, list[float]] = field(default_factory=lambda: defaultdict(list))
    runner: FakeRunner = field(default_factory=FakeRunner)
    meter: StepMeter = field(init=False)
    asked: list[RequestId] = field(default_factory=list)
    on_end: Callable[[RequestId, FinishReason], None] = lambda _name, _reason: None

    def __post_init__(self) -> None:
        self.meter = StepMeter(self.scheduler.latency, self.scheduler.step_costs)

    def cost_ms(self, step: StepInput) -> float:
        prompt = 0 if step.mode is ForwardMode.DECODE else step.prefill_count
        tokens = sum(step.rows_per_request[:prompt])
        cost = _rows_ms(step.num_rows, shared=prompt > 0) + max(0, tokens - 64) * TOKEN_MS
        return cost + CONTEXT_MS * sum(step.start_positions[prompt:])

    def step(self) -> StepInput | None:
        step = self.scheduler.schedule()
        if step is None:
            return None
        began = self.now
        self.now += (self.cost_ms(step) + self.hiccup(len(self.steps))) / 1000.0
        self.steps.append(step)
        self.meter.note(step, began=began, ended=self.now)
        self.scheduler.update(self.runner.execute(step))
        for event in self.scheduler.take_events():
            self.token_at[event.request_id] += [self.now] * len(event.token_ids)
            if event.finish_reason is not None:
                self.on_end(event.request_id, event.finish_reason)
        return step

    def run(self, until: Callable[[], bool], most: int = 5000) -> None:
        for _ in range(most):
            if until():
                return
            assert self.step() is not None
        raise AssertionError(f"not reached in {most} steps")

    def gaps_ms(self, name: str) -> list[float]:
        times = self.token_at[RequestId(name)]
        return [1000.0 * (b - a) for a, b in itertools.pairwise(times)]


def _device(kv: KVCacheManager | None = None, **config: object) -> _Device:
    device: _Device
    scheduler = Scheduler(
        SchedulerConfig(
            max_running=8,
            max_tokens_per_step=8192,
            policy="priority",
            step_composer="mixed_budget",
            **config,  # pyright: ignore[reportArgumentType]
        ),
        kv or make_kv(num_blocks=20_001, max_requests=8, max_blocks=6000),
        clock=lambda: device.now,
    )
    device = _Device(scheduler)
    return device


def _ask(
    name: str, tokens: int, output: int, *, tbt: float | None = None, priority: int = 0
) -> TokenizedRequest:
    return replace(make_request(name, tokens, max_tokens=output, priority=priority), tbt_slo_ms=tbt)


def _warm(device: _Device) -> None:
    """Measure both kinds of step once, as the first requests of a server do."""
    device.scheduler.add_request(_ask("warm", 2000, 8))
    device.run(lambda: not device.scheduler.has_unfinished)


def test_a_target_below_what_a_decode_step_takes_does_not_stop_prefill() -> None:
    """50 ms cannot be met with 61 ms steps. Holding prompts back then helps nobody."""
    device = _device(tpot_slo_ms=50.0)
    _warm(device)
    device.scheduler.add_request(_ask("answer", 1000, 400))
    device.run(lambda: bool(device.token_at[RequestId("answer")]))
    device.scheduler.add_request(_ask("prompt", 512, 4))
    device.run(lambda: bool(device.token_at[RequestId("prompt")]))

    assert len(device.token_at[RequestId("answer")]) < 400  # it did not wait for the other's end
    assert max(device.gaps_ms("answer")) < 1.25 * SOLO_MS


def test_requests_without_a_target_do_not_hold_prompts_back() -> None:
    device = _device()
    _warm(device)
    device.scheduler.add_request(_ask("answer", 1000, 200))
    device.run(lambda: bool(device.token_at[RequestId("answer")]))
    device.scheduler.add_request(_ask("prompt", 6000, 4))
    before = len(device.steps)
    device.run(lambda: bool(device.token_at[RequestId("prompt")]))
    assert len(device.steps) - before <= 2


def test_an_interactive_answer_keeps_its_pace_among_background_work() -> None:
    """What decodes along, and not only the prompts, must leave room under the target."""
    device = _device()
    _warm(device)
    for index in range(4):
        device.scheduler.add_request(_ask(f"bg{index}", 6000, 300, priority=-1))
    device.run(lambda: all(device.token_at[RequestId(f"bg{i}")] for i in range(4)))
    target = 1.15 * SOLO_MS
    device.scheduler.add_request(_ask("chat", 1000, 120, tbt=target))
    device.scheduler.add_request(_ask("late", 4000, 4, priority=-1))
    device.run(lambda: len(device.token_at[RequestId("chat")]) == 120)

    gaps = sorted(device.gaps_ms("chat"))
    assert gaps[int(0.99 * len(gaps))] <= target * 1.01
    # Without any prompt, decoding all five in every step would be over the target already.
    together = _rows_ms(5) + CONTEXT_MS * (1000 + 4 * 6000)
    assert together > target
    # The background goes on meanwhile, all of it.
    during = device.token_at[RequestId("chat")][0]
    for index in range(4):
        assert sum(at > during for at in device.token_at[RequestId(f"bg{index}")]) >= 10


def test_one_slow_step_does_not_stop_prefill() -> None:
    device = _device()
    _warm(device)
    target = 1.15 * SOLO_MS
    device.scheduler.add_request(_ask("chat", 1000, 400, tbt=target))
    device.run(lambda: bool(device.token_at[RequestId("chat")]))
    device.scheduler.add_request(_ask("prompt", 6000, 1, priority=-1))
    for _ in range(40):
        device.step()
    slow = len(device.steps)
    device.hiccup = lambda step: 400.0 if step == slow else 0.0
    marks = [device.scheduler.get(RequestId("prompt")).computed]  # pyright: ignore[reportOptionalMemberAccess]
    for _ in range(3):
        for _ in range(20):
            device.step()
        marks.append(device.scheduler.get(RequestId("prompt")).computed)  # pyright: ignore[reportOptionalMemberAccess]
    steps = [b - a for a, b in itertools.pairwise(marks)]
    assert steps[0] > 0
    assert steps[-1] >= 20 * 14  # steps of 16 rows fit under the target, steps of 32 do not


@pytest.mark.parametrize("limit_ms", [90.0, 120.0, 240.0])
def test_mixed_steps_do_not_make_prefill_look_slower(limit_ms: float) -> None:
    """The decode rows of a mixed step cost what they cost alone; the rest is the prompt's."""
    device = _device(tpot_slo_ms=limit_ms)
    _warm(device)
    device.scheduler.add_request(_ask("answer", 1000, 400))
    device.run(lambda: bool(device.token_at[RequestId("answer")]))
    device.scheduler.add_request(_ask("prompt", 7000, 1))
    device.run(lambda: bool(device.token_at[RequestId("prompt")]))

    assert max(step.num_rows for step in device.steps[-5:]) <= 1024
    estimate = device.scheduler.latency.prefill_seconds(PrefillWork.between(0, 8000))
    # Up to 64 prompt tokens are free in a step here, so small chunks are a little cheaper.
    assert estimate == pytest.approx(8.0 * TOKEN_MS, rel=0.25)


def test_what_cannot_share_a_step_still_gets_steps_of_its_own() -> None:
    """Models with recurrent state never mix; their prompts must not wait for every answer."""
    kv = make_kv(num_blocks=4001, max_requests=8, max_blocks=1200, state_slots=StateSlotPool(9))
    device = _device(kv)
    _warm(device)
    target = 1.15 * SOLO_MS
    device.scheduler.add_request(_ask("chat", 1000, 400, tbt=target))
    device.run(lambda: bool(device.token_at[RequestId("chat")]))
    device.scheduler.add_request(_ask("prompt", 320, 2))
    device.run(lambda: bool(device.token_at[RequestId("prompt")]))
    assert len(device.token_at[RequestId("chat")]) < 400
    assert all(step.mode is not ForwardMode.MIXED for step in device.steps)


@pytest.mark.parametrize("gated", [False, True])
def test_work_that_would_run_out_of_time_is_refused_before_it_begins(gated: bool) -> None:
    """Somebody chats all the time, and eight clients want answers within 20 seconds.

    One background row fits beside the chat, so the answers of eight take a minute.
    """
    device = _device(slo_admission=gated, default_ttft_slo_ms=60_000.0 if gated else None)
    for index in range(10):
        device.scheduler.add_request(_ask(f"warm{index}", 1000, 8))
        device.run(lambda: not device.scheduler.has_unfinished)
    target = 1.15 * SOLO_MS
    ended: dict[RequestId, FinishReason] = {}
    device.on_end = ended.__setitem__
    refused: list[str] = []
    asked = 0
    chat = ""
    began = device.now
    while device.now < began + 60.0:
        if not chat or RequestId(chat) in ended:
            chat = f"chat{asked}"
            device.scheduler.add_request(_ask(chat, 800, 64, tbt=target))
            asked += 1
        waiting = sum(name.startswith("bg") and name not in ended for name in device.asked)
        if waiting < 8 and len(device.steps) % 10 == 0:
            request = replace(_ask(f"bg{asked}", 3000, 128, priority=-1), timeout_s=20.0)
            asked += 1
            try:
                device.scheduler.add_request(request)
                device.asked.append(request.request_id)
            except OverloadedError as exc:
                refused.append(str(exc.context["reason"]))
        device.step()
    reasons = [reason for name, reason in ended.items() if name.startswith("bg")]
    timeouts = reasons.count(FinishReason.TIMEOUT)
    if not gated:
        assert timeouts >= 4  # what happens when everybody is let in
        return
    assert "predicted_timeout" in refused
    assert timeouts == 0
    assert reasons.count(FinishReason.LENGTH) >= 4


def test_a_context_that_never_fits_beside_a_target_is_known_to_be_slow() -> None:
    device = _device()
    _warm(device)
    composer = device.scheduler.composer
    assert isinstance(composer, MixedBudgetComposer)
    assert composer.others_rate(1) is None  # nobody had a target yet
    device.scheduler.add_request(_ask("bg", 5000, 400, priority=-1))
    device.scheduler.add_request(_ask("chat", 800, 300, tbt=1.15 * SOLO_MS))
    device.run(lambda: len(device.token_at[RequestId("chat")]) == 300)

    small = composer.others_rate(1, context=5000)
    large = composer.others_rate(1, context=40_000)
    assert small is not None
    assert large is not None
    assert small > 10.0  # a row in nearly every step
    assert large < 0.3 * small
