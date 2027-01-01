"""The Rust-backed scheduler refuses what the Python one does, before its core hears of a request.

The core is a stand-in that only counts requests, because the gate sits in the wrapper in front of
it; the tests that need the compiled core are in ``test_native_scheduler.py``.
"""

from __future__ import annotations

import sys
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

    @property
    def num_waiting(self) -> int:
        return len(self.ids)

    def add_request(self, request_id: str, *_: object) -> None:
        if self.full:
            raise ValueError("the waiting queue is full")
        self.ids.append(request_id)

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
