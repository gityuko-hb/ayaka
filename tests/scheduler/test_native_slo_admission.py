"""The Rust-backed scheduler refuses what the Python one does, before its core hears of a request.

The core is a stand-in that only counts requests, because the gate sits in the wrapper in front of
it; the tests that need the compiled core are in ``test_native_scheduler.py``.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import OverloadedError
from ayaka.scheduler.native import NativeScheduler
from ayaka.scheduler.scheduler import Scheduler
from ayaka.scheduler.slo_admission import PrefillWork
from fake_runner import make_kv, make_request, rid

pytestmark = pytest.mark.unit


class _Core:
    """Keeps the ids it was given; nothing runs."""

    full = False

    def __init__(self, **options: Any) -> None:
        self.free = [count - 1 for count in options["num_blocks_per_group"]]
        self.ids: list[str] = []
        self.added_args: list[tuple[object, ...]] = []
        self.observed_steps: list[tuple[int, int, float]] = []

    @property
    def num_waiting(self) -> int:
        return len(self.ids)

    def add_request(self, request_id: str, *args: object) -> None:
        if self.full:
            raise ValueError("the waiting queue is full")
        self.ids.append(request_id)
        self.added_args.append((request_id, *args))

    def observe_step(self, decode_batch: int, prefill_tokens: int, step_ms: float) -> None:
        self.observed_steps.append((decode_batch, prefill_tokens, step_ms))

    def cached_prefix_blocks(self, tokens: list[int], salt: str | None) -> int:
        del tokens, salt
        return 0

    def snapshot(self) -> SimpleNamespace:
        return SimpleNamespace(num_running=0, num_preempted=0, free_blocks=self.free)


@pytest.fixture
def _native(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("ayaka_native")
    module.NativeSchedulerCore = _Core  # type: ignore[attr-defined]  # the stand-in
    monkeypatch.setitem(sys.modules, "ayaka_native", module)


def _measured[S: (Scheduler, NativeScheduler)](scheduler: S) -> S:
    for _ in range(8):
        scheduler.latency.observe_prefill(PrefillWork.between(0, 1000), 1.0)
    return scheduler


@pytest.mark.usefixtures("_native")
@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_both_schedulers_refuse_the_same_requests(policy: Any) -> None:
    config = SchedulerConfig(slo_admission=True, default_ttft_slo_ms=60.0, policy=policy)
    answers: list[list[str]] = []
    for scheduler in (
        _measured(Scheduler(config, make_kv(), clock=lambda: 0.0)),
        _measured(NativeScheduler(config, make_kv(), clock=lambda: 0.0)),
    ):
        seen: list[str] = []
        for index, (length, priority) in enumerate(
            [(30, 0), (25, 0), (20, 0), (8, 1), (5, 0), (4, -1), (40, 2)]
        ):
            try:
                scheduler.add_request(make_request(index, length, priority=priority))
                seen.append("admitted")
            except OverloadedError as exc:
                seen.append(f"{exc.context['predicted_ttft_ms']}")
        answers.append(seen)

    assert answers[0] == answers[1]
    assert "admitted" in answers[0]
    assert len(set(answers[0])) > 1


@pytest.mark.usefixtures("_native")
def test_neither_a_refused_nor_a_failed_request_is_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    config = SchedulerConfig(slo_admission=True, default_ttft_slo_ms=30.0)
    scheduler = _measured(NativeScheduler(config, make_kv(), clock=lambda: 0.0))
    scheduler.add_request(make_request("first", 40))
    gate = scheduler._gate  # pyright: ignore[reportPrivateUsage]
    assert gate is not None

    with pytest.raises(OverloadedError, match="first token"):
        scheduler.add_request(make_request("late", 8))
    monkeypatch.setattr(_Core, "full", True)
    with pytest.raises(OverloadedError, match="full"):
        scheduler.add_request(make_request("lost", 8), may_refuse=False)

    assert gate.backlog.waiting() == (PrefillWork.between(0, 40), 1)
    assert scheduler.get(rid("late")) is None


@pytest.mark.usefixtures("_native")
def test_native_forwards_observe_step_and_slo_fields() -> None:
    config = SchedulerConfig(
        policy="slo_slack",
        step_composer="mixed_budget",
        tpot_slo_ms=40.0,
    )
    scheduler = _measured(NativeScheduler(config, make_kv(), clock=lambda: 1.0))
    req = replace(make_request("slo-req", 10), ttft_slo_ms=250.0, tbt_slo_ms=25.0)
    scheduler.add_request(req)
    scheduler.observe_step(decode_batch=2, prefill_tokens=16, step_ms=12.5)

    core: Any = scheduler._core  # pyright: ignore[reportPrivateUsage]
    assert core.observed_steps == [(2, 16, 12.5)]
    assert len(core.added_args) == 1
    # Trailing positional args: tbt_slo_ms, ttft_target_us, est_prefill_us
    assert core.added_args[0][11] == pytest.approx(25.0)
    assert core.added_args[0][12] == 1_250_000
    assert core.added_args[0][13] == 10_000
