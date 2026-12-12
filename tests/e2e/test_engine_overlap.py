"""The overlap benchmark must count every streamed fragment."""

import asyncio
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.unit


def _generate(monkeypatch: pytest.MonkeyPatch, chunks: list[tuple[int, ...]], count: int) -> Any:
    path = Path(__file__).resolve().parents[2] / "benchmarks/e2e/engine_overlap.py"
    monkeypatch.setattr(sys, "path", sys.path.copy())
    generate = runpy.run_path(str(path))["generate"]
    times = iter((1.0, 1.5, 2.5))
    monkeypatch.setitem(generate.__globals__, "time", SimpleNamespace(perf_counter=times.__next__))

    async def stream() -> Any:
        for i, ids in enumerate(chunks):
            yield SimpleNamespace(
                outputs=[SimpleNamespace(token_ids=ids)] if ids else [],
                finished=i == len(chunks) - 1,
                usage=SimpleNamespace(prompt_tokens=5, cached_tokens=2, completion_tokens=count),
                error=None,
            )

    async def add(request: Any) -> Any:
        return stream()

    return asyncio.run(generate(SimpleNamespace(add=add), "test", "abc", count))


def test_streamed_ids_and_token_latency(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _generate(monkeypatch, [(), (2,), (3, 3), ()], 3)
    assert result.ids == (2, 3, 3)
    assert result.tokens == 3
    assert result.ttft == 0.5
    assert result.tpot == 0.5
    assert (result.prompt_tokens, result.cached_tokens) == (5, 2)


def test_short_stream_is_not_a_valid_run(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="expected 3"):
        _generate(monkeypatch, [(1,), (2,)], 3)
