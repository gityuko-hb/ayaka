"""Each engine cycle times the scheduler's plan and the output work apart from the runner's step.

The engine's clock is replaced by one that moves one second per reading, so every interval the
cycle measures is exactly one reading long and the three times can be told apart.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.params import SamplingParams  # noqa: E402
from ayaka.core.request import GenerateRequest  # noqa: E402
from ayaka.core.types import RequestId  # noqa: E402
from ayaka.engine.build import build_engine  # noqa: E402
from tiny_model import tiny_engine_config, tiny_tokenizer, write_tiny_gpt2  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

    from ayaka.metrics.stats import IterationStats

pytestmark = pytest.mark.unit


class _Recorder:
    def __init__(self) -> None:
        self.records: list[IterationStats] = []

    def record(self, stats: IterationStats) -> None:
        self.records.append(stats)

    def log(self) -> None:
        return None


class _Ticking:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


def test_every_step_reports_its_schedule_and_output_time(tmp_path: Path) -> None:
    checkpoint = write_tiny_gpt2(tmp_path)
    recorder = _Recorder()
    engine = build_engine(
        tiny_engine_config(checkpoint.directory),
        tokenizer=tiny_tokenizer(),
        stat_loggers=(recorder,),
    )
    engine._clock = _Ticking()  # pyright: ignore[reportPrivateUsage]  # count the readings
    try:
        engine.add_request(
            GenerateRequest(
                request_id=RequestId("r"),
                prompt="Hello there",
                sampling=SamplingParams(max_tokens=4, temperature=0.0, ignore_eos=True),
            )
        )
        while engine.has_unfinished:
            engine.step()
    finally:
        engine.shutdown()

    assert len(recorder.records) >= 4  # a prefill and the decode steps
    for stats in recorder.records:
        assert stats.schedule_seconds == 1.0
        assert stats.step_seconds == 1.0
        assert stats.output_seconds == 1.0
