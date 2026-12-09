"""Outputs made on the output thread are the outputs the engine thread makes.

``AsyncLLM`` supports making outputs on a thread of its own (opt-in via ``output_thread=True``).
These tests run the same requests with the thread and without it on the tiny GPT-2 and compare
everything a caller sees, stop strings included (their abort reaches the scheduler a cycle later),
and check that a failure on the thread kills the engine instead of hanging it.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest

pytest.importorskip("torch")

from ayaka.core.params import SamplingParams
from ayaka.core.request import GenerateRequest
from ayaka.core.types import FinishReason, RequestId
from ayaka.engine.async_llm import AsyncLLM
from ayaka.engine.build import build_engine
from tiny_model import (  # needs the importorskip above
    TinyCheckpoint,
    tiny_engine_config,
    tiny_tokenizer,
    write_tiny_gpt2,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from ayaka.core.outputs import RequestOutput

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> TinyCheckpoint:
    return write_tiny_gpt2(tmp_path_factory.mktemp("tiny-gpt2"))


def _run[T](
    checkpoint: TinyCheckpoint,
    body: Callable[[AsyncLLM], Awaitable[T]],
    *,
    output_thread: bool,
) -> T:
    engine = build_engine(tiny_engine_config(checkpoint.directory), tokenizer=tiny_tokenizer())
    llm = AsyncLLM(engine, output_thread=output_thread)

    async def main() -> T:
        llm.start()
        try:
            return await body(llm)
        finally:
            await llm.shutdown(0.0)

    return asyncio.run(main())


def _request(name: str, prompt: str, count: int, **more: Any) -> GenerateRequest:
    options: dict[str, Any] = {"temperature": 0.0, "ignore_eos": True, **more}
    sampling = SamplingParams(max_tokens=count, **options)
    return GenerateRequest(request_id=RequestId(name), prompt=prompt, sampling=sampling)


async def _whole(llm: AsyncLLM, request: GenerateRequest) -> tuple[str, list[int], Any, Any]:
    outputs: list[RequestOutput] = [output async for output in await llm.add(request)]
    last = outputs[-1]
    texts: dict[int, str] = {}
    for output in outputs:
        for completion in output.outputs:
            texts[completion.index] = texts.get(completion.index, "") + completion.text
    ids = [token for output in outputs for c in output.outputs for token in c.token_ids]
    reasons = sorted(
        (c.index, c.finish_reason, c.stop_reason) for c in last.outputs if c.finish_reason
    )
    return "|".join(texts[i] for i in sorted(texts)), ids, reasons, last.usage.completion_tokens


def _both[T](checkpoint: TinyCheckpoint, body: Callable[[AsyncLLM], Awaitable[T]]) -> list[T]:
    return [_run(checkpoint, body, output_thread=flag) for flag in (False, True)]


def test_concurrent_requests_get_the_same_outputs(checkpoint: TinyCheckpoint) -> None:
    async def body(llm: AsyncLLM) -> list[Any]:
        requests = [
            _request("a", "hello", 9),
            _request("b", "another prompt", 5),
            _request("c", "x", 7, n=2, temperature=1.0, seed=4),
        ]
        return list(await asyncio.gather(*(_whole(llm, r) for r in requests)))

    without, with_thread = _both(checkpoint, body)

    assert with_thread == without


def test_a_stop_string_cuts_the_same_text_and_counts(checkpoint: TinyCheckpoint) -> None:
    async def plain(llm: AsyncLLM) -> str:
        text, _, _, _ = await _whole(llm, _request("p", "hello", 12))
        return text

    text = _run(checkpoint, plain, output_thread=False)
    stop = text[5:7]
    assert stop
    assert stop not in text[:6]

    async def body(llm: AsyncLLM) -> Any:
        return await _whole(llm, _request("s", "hello", 12, stop=(stop,)))

    without, with_thread = _both(checkpoint, body)

    assert with_thread == without
    cut, _, reasons, _ = with_thread
    assert cut == text[: text.index(stop)]
    assert reasons == [(0, FinishReason.STOP, stop)]


def test_a_failure_on_the_output_thread_kills_the_engine(checkpoint: TinyCheckpoint) -> None:
    async def body(llm: AsyncLLM) -> RequestOutput:
        processor = llm.engine._output  # break the processor the thread runs

        def broken(*_: object) -> list[RequestOutput]:
            raise RuntimeError("boom")

        processor.process = broken  # type: ignore[method-assign]  # inject the failure
        outputs = [output async for output in await llm.add(_request("x", "hello", 4))]
        return outputs[-1]

    last = _run(checkpoint, body, output_thread=True)

    assert last.finished
    assert last.error is not None
    assert last.error.code == "engine_dead"


def test_a_failure_after_the_last_sequence_ends_still_kills_the_engine(
    checkpoint: TinyCheckpoint,
) -> None:
    """A crash in delivery after _end_sequence (num_active == 0) must not hang AsyncLLM."""

    async def body(llm: AsyncLLM) -> RequestOutput:
        def broken_deliver(_: list[RequestOutput]) -> None:
            raise RuntimeError("deliver boom")

        llm.engine._on_outputs = broken_deliver  # pyright: ignore[reportPrivateUsage]
        outputs = [output async for output in await llm.add(_request("y", "hello", 1))]
        return outputs[-1]

    last = _run(checkpoint, body, output_thread=True)

    assert last.finished
    assert last.error is not None
    assert last.error.code == "engine_dead"
