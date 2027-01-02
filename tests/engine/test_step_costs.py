"""The engine measures its prefill and decode steps, each by the time the device spent on it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.params import SamplingParams  # noqa: E402
from ayaka.core.request import GenerateRequest  # noqa: E402
from ayaka.core.types import ForwardMode, RequestId  # noqa: E402
from ayaka.engine.build import build_engine  # noqa: E402
from ayaka.scheduler.slo_admission import PrefillWork  # noqa: E402
from ayaka.scheduler.step import StepInput  # noqa: E402
from tiny_model import tiny_engine_config, tiny_tokenizer, write_tiny_gpt2  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from ayaka.engine.core import EngineCore

pytestmark = pytest.mark.unit


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[EngineCore]:
    checkpoint = write_tiny_gpt2(tmp_path)
    core = build_engine(tiny_engine_config(checkpoint.directory), tokenizer=tiny_tokenizer())
    yield core
    core.shutdown()


class _Timeline:
    """Feeds steps to the engine's accounting at chosen clock readings."""

    def __init__(self, engine: EngineCore) -> None:
        self.now = 0.0
        self._engine = engine
        engine._clock = lambda: self.now  # pyright: ignore[reportPrivateUsage]

    def answer(
        self, mode: ForwardMode, *, launched: float, at: float, rows: int = 1, ends: bool = True
    ) -> None:
        step = StepInput(
            step_id=1,
            mode=mode,
            request_ids=(RequestId("r"),),
            batch_rows=(0,),
            rows_per_request=(rows,),
            start_positions=(0,),
            tokens=((1,) * rows,),
            need_logits=(ends,),
            sampling_params=(SamplingParams(),),
        )
        self.now = at
        self._engine._note_step(step, at - launched, failed=False)  # pyright: ignore[reportPrivateUsage]


def test_a_run_without_a_disk_cache_measures_both_kinds_of_step(engine: EngineCore) -> None:
    assert engine.kv.disk_prefix is None
    engine.add_request(
        GenerateRequest(
            request_id=RequestId("r"),
            prompt="a" * 100,
            sampling=SamplingParams(max_tokens=4, temperature=0.0, ignore_eos=True),
        )
    )
    while engine.has_unfinished:
        engine.step()

    latency = engine.scheduler.latency
    assert latency.prefill_samples == 1
    assert latency.decode_step_seconds is not None


def test_a_step_launched_behind_another_counts_from_that_ones_answer(engine: EngineCore) -> None:
    timeline = _Timeline(engine)
    timeline.answer(ForwardMode.DECODE, launched=10.0, at=11.0)
    # Launched at 10.5 while the first one ran: the device worked on it from 11 to 12.
    timeline.answer(ForwardMode.DECODE, launched=10.5, at=12.0)

    assert engine.scheduler.latency.decode_step_seconds == pytest.approx(1.0)


def test_a_decode_step_behind_an_unfinished_prefill_is_not_measured(engine: EngineCore) -> None:
    timeline = _Timeline(engine)
    # The chunk samples nothing, so its step returned at once and the decode waited for it.
    timeline.answer(ForwardMode.PREFILL, launched=10.0, at=10.1, rows=128, ends=False)
    timeline.answer(ForwardMode.DECODE, launched=10.1, at=15.0)

    latency = engine.scheduler.latency
    assert latency.decode_step_seconds is None
    assert latency.prefill_samples == 0


def test_the_chunks_of_one_prompt_give_one_rate(engine: EngineCore) -> None:
    timeline = _Timeline(engine)
    timeline.answer(ForwardMode.PREFILL, launched=10.0, at=10.1, rows=128, ends=False)
    timeline.answer(ForwardMode.PREFILL, launched=10.1, at=12.0, rows=72)

    latency = engine.scheduler.latency
    assert latency.prefill_samples == 1
    assert latency.prefill_seconds(PrefillWork.between(0, 200)) == pytest.approx(2.0)


def test_verify_does_not_pollute_decode_and_mixed_observes_prefill_only(
    engine: EngineCore,
) -> None:
    timeline = _Timeline(engine)
    verify = StepInput(
        step_id=1,
        mode=ForwardMode.VERIFY,
        request_ids=(RequestId("r"),),
        batch_rows=(0,),
        rows_per_request=(4,),
        start_positions=(10,),
        tokens=((1,),),
        need_logits=(True,),
        sampling_params=(SamplingParams(),),
    )
    timeline.now = 5.0
    engine._note_step(verify, 0.5, failed=False)  # pyright: ignore[reportPrivateUsage]
    assert engine.scheduler.latency.decode_step_seconds is None

    # Python ``_plan_mixed`` emits ``PREFILL`` with 1-row decode entries ahead of prefill chunks.
    plan_mixed = StepInput(
        step_id=2,
        mode=ForwardMode.PREFILL,
        request_ids=(RequestId("dec"), RequestId("pf")),
        batch_rows=(0, 1),
        rows_per_request=(1, 128),
        start_positions=(10_000, 0),
        tokens=((1,), (1,) * 128),
        need_logits=(True, True),
        sampling_params=(SamplingParams(), SamplingParams()),
        output_lengths=(5, 0),
    )
    timeline.now = 6.0
    engine._note_step(plan_mixed, 1.0, failed=False)  # pyright: ignore[reportPrivateUsage]
    assert engine.scheduler.latency.prefill_samples == 1
    # Only the 128 prefill rows at [0, 128) were counted, not the decode row at pos 10_000.
    assert engine.scheduler.latency.prefill_seconds(PrefillWork.between(0, 128)) == pytest.approx(
        1.0
    )

    # ``ForwardMode.MIXED`` puts prefill chunks in ``[:prefill_count]``.
    mixed = StepInput(
        step_id=3,
        mode=ForwardMode.MIXED,
        request_ids=(RequestId("pf2"), RequestId("dec2")),
        batch_rows=(0, 1),
        rows_per_request=(128, 1),
        start_positions=(0, 10_000),
        tokens=((1,) * 128, (1,)),
        need_logits=(True, True),
        sampling_params=(SamplingParams(), SamplingParams()),
        prefill_count=1,
    )
    timeline.now = 7.0
    engine._note_step(mixed, 1.0, failed=False)  # pyright: ignore[reportPrivateUsage]
    assert engine.scheduler.latency.prefill_samples == 2
