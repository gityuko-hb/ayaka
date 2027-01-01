"""``slo_admission`` through the engine: families, prewarming, the offline API and the 429."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.errors import OverloadedError  # noqa: E402
from ayaka.core.params import SamplingParams  # noqa: E402
from ayaka.core.request import GenerateRequest  # noqa: E402
from ayaka.core.types import RequestId  # noqa: E402
from ayaka.engine.build import build_engine  # noqa: E402
from ayaka.engine.llm import LLM  # noqa: E402
from ayaka.scheduler.slo_admission import PrefillWork  # noqa: E402
from tiny_model import tiny_engine_config, tiny_tokenizer, write_tiny_gpt2  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from ayaka.engine.core import EngineCore

pytestmark = pytest.mark.unit


def _request(name: str, *, n: int = 1, prompt: str = "Hello there") -> GenerateRequest:
    return GenerateRequest(
        request_id=RequestId(name),
        prompt=prompt,
        sampling=SamplingParams(max_tokens=4, n=n, seed=1, ignore_eos=True),
    )


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[EngineCore]:
    """An engine that measured one second per token, so anything queued makes the next one late."""
    checkpoint = write_tiny_gpt2(tmp_path)
    config = tiny_engine_config(checkpoint.directory)
    scheduler = replace(config.scheduler, slo_admission=True, default_ttft_slo_ms=100.0)
    core = build_engine(replace(config, scheduler=scheduler), tokenizer=tiny_tokenizer())
    for _ in range(8):
        core.scheduler.latency.observe_prefill(PrefillWork.between(0, 64), 64.0)
    yield core
    core.shutdown()


def _finish(engine: EngineCore) -> set[str]:
    ended: set[str] = set()
    while engine.has_unfinished:
        ended |= {str(out.request_id) for out in engine.step() if out.finished}
    return ended


def test_the_sequences_of_an_admitted_request_are_not_refused(engine: EngineCore) -> None:
    engine.add_request(_request("family", n=3))

    with pytest.raises(OverloadedError):
        engine.add_request(_request("next"))

    assert _finish(engine) == {"family"}
    engine.add_request(_request("next"))  # the refused id was never in use
    assert _finish(engine) == {"next"}


def test_prewarming_is_not_refused(engine: EngineCore) -> None:
    engine.add_request(_request("first"))

    assert engine.prewarm([5] * 40) > 0


def test_the_offline_api_waits_instead_of_losing_requests(engine: EngineCore) -> None:
    llm = LLM(engine)

    outputs = llm.generate([_request(str(i), prompt="abc" * (i + 1)) for i in range(5)])

    assert isinstance(outputs, list)
    assert [len(out.outputs[0].token_ids) for out in outputs] == [4] * 5
