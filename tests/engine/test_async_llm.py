"""The asynchronous facade on the tiny GPT-2: streams, cancellation, slow readers and shutdown.

Every test runs its own event loop with ``asyncio.run``. The oracle is ``greedy_reference`` and the
synchronous facade: a greedy request must give the same tokens through either.
"""

from __future__ import annotations

import asyncio
import sys
import threading
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.core.errors import (
    EngineDeadError,
    EngineError,
    InvalidRequestError,
    UnsupportedFeatureError,
)
from ayaka.core.outputs import CompletionOutput, RequestOutput, TokenLogprob, Usage
from ayaka.core.params import SamplingParams
from ayaka.core.request import GenerateRequest, TokenizedRequest
from ayaka.core.types import FinishReason, RequestId
from tokenizer_fakes import BOS

torch: Any = pytest.importorskip("torch")

from ayaka.engine.async_llm import AsyncLLM, RequestStream, merge_outputs  # noqa: E402
from ayaka.engine.build import build_engine  # noqa: E402
from ayaka.engine.seam import EngineState  # noqa: E402
from tiny_model import (  # noqa: E402  # needs the importorskip above
    TinyCheckpoint,
    assert_cache_released,
    greedy_reference,
    tiny_engine_config,
    tiny_tokenizer,
    write_tiny_gpt2,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from ayaka.scheduler.step import StepOutput

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> TinyCheckpoint:
    return write_tiny_gpt2(tmp_path_factory.mktemp("tiny-gpt2"))


def _request(name: str, prompt: str, max_tokens: int, **more: Any) -> GenerateRequest:
    return GenerateRequest(
        request_id=RequestId(name),
        prompt=prompt,
        sampling=SamplingParams(temperature=0.0, max_tokens=max_tokens, **more),
    )


def _expected(checkpoint: TinyCheckpoint, prompt: str, count: int) -> list[int]:
    return greedy_reference(checkpoint.state, checkpoint.config, [BOS, *prompt.encode()], count)


def _run(
    checkpoint: TinyCheckpoint,
    body: Callable[[AsyncLLM], Awaitable[None]],
    *,
    max_pending: int = 64,
    grace: float = 0.0,
) -> AsyncLLM:
    """Build an engine, start the facade in a fresh loop, run ``body``, then shut it down."""
    engine = build_engine(tiny_engine_config(checkpoint.directory), tokenizer=tiny_tokenizer())
    llm = AsyncLLM(engine, max_pending=max_pending)

    async def main() -> None:
        llm.start()
        try:
            await body(llm)
        finally:
            await llm.shutdown(grace)

    asyncio.run(main())
    return llm


async def _collect(stream: RequestStream) -> list[RequestOutput]:
    return [output async for output in stream]


def _tokens(outputs: list[RequestOutput]) -> list[int]:
    return [token for output in outputs for token in output.outputs[0].token_ids]


class TestGenerate:
    def test_a_stream_gives_the_reference_tokens_and_ends_once(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        seen: list[RequestOutput] = []

        async def body(llm: AsyncLLM) -> None:
            seen.extend(await _collect(await llm.add(_request("a", "hello", 8))))

        llm = _run(checkpoint, body)

        assert _tokens(seen) == _expected(checkpoint, "hello", 8)
        assert [output.finished for output in seen] == [False] * (len(seen) - 1) + [True]
        assert seen[-1].outputs[0].finish_reason is FinishReason.LENGTH
        assert seen[-1].usage.completion_tokens == 8
        assert llm.num_streams == 0

    def test_concurrent_requests_each_get_their_own_tokens(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        prompts = {"one": ("first prompt", 6), "two": ("a second, longer prompt", 9), "3": ("x", 4)}
        results: dict[str, list[int]] = {}

        async def body(llm: AsyncLLM) -> None:
            async def one(name: str, prompt: str, count: int) -> None:
                outputs = [o async for o in llm.generate(_request(name, prompt, count))]
                results[name] = _tokens(outputs)

            await asyncio.gather(*(one(name, *spec) for name, spec in prompts.items()))

        _run(checkpoint, body)

        for name, (prompt, count) in prompts.items():
            assert results[name] == _expected(checkpoint, prompt, count), name

    def test_an_unsupported_feature_is_refused_at_admission(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        async def body(llm: AsyncLLM) -> None:
            with pytest.raises(UnsupportedFeatureError, match="return_sampling_support"):
                await llm.add(_request("lp", "x", 2, return_sampling_support=True))
            assert llm.num_streams == 0
            # The engine is still fine.
            assert len(await _collect(await llm.add(_request("ok", "x", 2)))) >= 1

        _run(checkpoint, body)

    def test_a_running_id_cannot_be_used_twice(self, checkpoint: TinyCheckpoint) -> None:
        async def body(llm: AsyncLLM) -> None:
            stream = await llm.add(_request("same", "x", 20))
            with pytest.raises(EngineError, match="already running"):
                await llm.add(_request("same", "y", 2))
            await _collect(stream)

        _run(checkpoint, body)

    def test_a_request_before_start_is_refused(self, checkpoint: TinyCheckpoint) -> None:
        engine = build_engine(tiny_engine_config(checkpoint.directory), tokenizer=tiny_tokenizer())
        llm = AsyncLLM(engine)

        async def main() -> None:
            with pytest.raises(EngineError, match="not started"):
                await llm.add(_request("early", "x", 2))
            await llm.shutdown()

        asyncio.run(main())


class TestPreparation:
    def test_a_request_is_prepared_off_the_engine_thread_and_admitted_on_it(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        threads: dict[str, str] = {}

        async def body(llm: AsyncLLM) -> None:
            engine = llm.engine
            prepare, admit = engine.prepare, engine.admit

            def spy_prepare(request: GenerateRequest) -> TokenizedRequest:
                threads["prepare"] = threading.current_thread().name
                return prepare(request)

            def spy_admit(
                request: TokenizedRequest, *, stream: bool = False, waited: float = 0.0
            ) -> None:
                threads["admit"] = threading.current_thread().name
                assert waited > 0.0  # the preparation at least
                admit(request, stream=stream, waited=waited)

            engine.prepare = spy_prepare  # type: ignore[method-assign]  # observe the call
            engine.admit = spy_admit  # type: ignore[method-assign]  # observe the call
            await _collect(await llm.add(_request("where", "x", 2)))

        _run(checkpoint, body)

        assert threads["admit"] == "ayaka-engine"
        assert threads["prepare"] != "ayaka-engine"

    def test_a_shutdown_that_begins_during_preparation_refuses_the_request(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        async def body(llm: AsyncLLM) -> None:
            engine = llm.engine
            prepare = engine.prepare
            entered, release = threading.Event(), threading.Event()

            def slow_prepare(request: GenerateRequest) -> TokenizedRequest:
                entered.set()
                release.wait(10.0)
                return prepare(request)

            engine.prepare = slow_prepare  # type: ignore[method-assign]  # hold the request there
            task = asyncio.create_task(llm.add(_request("late", "x", 2)))
            await asyncio.to_thread(entered.wait, 10.0)
            await llm.shutdown(0.0)
            release.set()
            # Refused either by the engine (already shut down) or by the facade; never left hanging.
            with pytest.raises(EngineError, match="shut"):
                await asyncio.wait_for(task, 10.0)
            assert llm.num_streams == 0

        _run(checkpoint, body)

    def test_a_request_refused_while_prepared_leaves_no_stream(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        async def body(llm: AsyncLLM) -> None:
            with pytest.raises(InvalidRequestError):
                await llm.add(_request("big", "x", 10_000))
            assert llm.num_streams == 0

        _run(checkpoint, body)


class TestCancellation:
    def test_abort_ends_the_stream_cancelled_and_frees_the_cache(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        async def body(llm: AsyncLLM) -> None:
            stream = await llm.add(_request("long", "go on", 100))
            await stream.wait()
            llm.abort(RequestId("long"))
            assert llm.num_streams == 0
            assert await llm.drain(5.0)
            assert_cache_released(llm.engine)

        _run(checkpoint, body)

    def test_leaving_a_generator_cancels_only_that_request(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        other: list[RequestOutput] = []

        async def body(llm: AsyncLLM) -> None:
            async def leave_early() -> None:
                generator = llm.generate(_request("leaver", "leave", 100))
                async for _ in generator:
                    break
                await generator.aclose()

            async def stay() -> None:
                other.extend([o async for o in llm.generate(_request("stayer", "stay", 12))])

            await asyncio.gather(leave_early(), stay())
            assert await llm.drain(5.0)
            assert_cache_released(llm.engine)

        _run(checkpoint, body)

        assert _tokens(other) == _expected(checkpoint, "stay", 12)
        assert other[-1].outputs[0].finish_reason is FinishReason.LENGTH

    def test_a_caller_cancelled_during_admission_leaves_nothing_behind(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        async def body(llm: AsyncLLM) -> None:
            task = asyncio.create_task(llm.add(_request("gone", "bye", 100)))
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert llm.num_streams == 0
            assert await llm.drain(5.0)
            assert_cache_released(llm.engine)

        _run(checkpoint, body)


class TestSlowReader:
    def test_a_reader_that_falls_behind_gets_merged_outputs_and_loses_nothing(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        outputs: list[RequestOutput] = []
        merged: list[int] = []

        async def body(llm: AsyncLLM) -> None:
            stream = await llm.add(_request("slow", "slow reader", 20))
            # Let the engine run the whole request before reading anything.
            assert await llm.drain(10.0)
            merged.append(stream.merged)
            outputs.extend(await _collect(stream))

        _run(checkpoint, body, max_pending=2)

        assert merged[0] > 0
        assert len(outputs) <= 2
        assert _tokens(outputs) == _expected(checkpoint, "slow reader", 20)
        assert outputs[-1].finished


class TestFailureAndShutdown:
    def test_shutdown_with_no_grace_cancels_what_is_running(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        last: list[RequestOutput] = []

        async def body(llm: AsyncLLM) -> None:
            stream = await llm.add(_request("cut", "cut short", 100))
            await stream.wait()
            await llm.shutdown(0.0)
            last.extend(await _collect(stream))
            with pytest.raises(EngineError, match="shutting down"):
                await llm.add(_request("late", "x", 2))

        llm = _run(checkpoint, body)

        assert last[-1].finished
        assert last[-1].outputs[0].finish_reason is FinishReason.CANCELLED
        assert llm.health().state is EngineState.STOPPED

    def test_shutdown_with_grace_lets_a_request_finish(self, checkpoint: TinyCheckpoint) -> None:
        last: list[RequestOutput] = []

        async def body(llm: AsyncLLM) -> None:
            stream = await llm.add(_request("short", "short", 5))
            await llm.shutdown(30.0)
            last.extend(await _collect(stream))

        _run(checkpoint, body)

        assert last[-1].outputs[0].finish_reason is FinishReason.LENGTH
        assert _tokens(last) == _expected(checkpoint, "short", 5)

    def test_a_dead_engine_ends_every_stream_with_an_error_and_refuses_more(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        last: list[RequestOutput] = []

        async def body(llm: AsyncLLM) -> None:
            def explode(step: Any, drafts: Any = None) -> StepOutput:
                del step, drafts
                raise RuntimeError("kernel on fire")

            llm.engine.runner.execute = explode  # type: ignore[method-assign]  # inject a failure
            stream = await llm.add(_request("doomed", "x", 5))
            last.extend(await _collect(stream))
            assert llm.health().state is EngineState.DEAD
            with pytest.raises(EngineDeadError):
                await llm.add(_request("after", "x", 2))

        llm = _run(checkpoint, body)

        [final] = last
        assert final.finished
        assert final.outputs[0].finish_reason is FinishReason.ERROR
        assert final.error is not None
        assert final.error.code == "engine_dead"
        assert llm.health().state is EngineState.DEAD


class TestMerge:
    def test_merging_concatenates_text_and_tokens_and_keeps_the_newer_end(self) -> None:
        first = RequestOutput(
            request_id=RequestId("r"),
            outputs=(CompletionOutput(index=0, token_ids=(1, 2), text="ab"),),
        )
        second = RequestOutput(
            request_id=RequestId("r"),
            outputs=(
                CompletionOutput(
                    index=0, token_ids=(3,), text="c", finish_reason=FinishReason.STOP
                ),
            ),
            finished=True,
            usage=Usage(prompt_tokens=4, completion_tokens=3),
        )

        merged = merge_outputs(first, second)

        assert merged.outputs[0].token_ids == (1, 2, 3)
        assert merged.outputs[0].text == "abc"
        assert merged.outputs[0].finish_reason is FinishReason.STOP
        assert merged.finished
        assert merged.usage.completion_tokens == 3

    def test_a_stream_merges_beyond_its_bound_and_drains_in_one(self) -> None:
        async def main() -> None:
            stream = RequestStream(RequestId("r"), max_pending=2)
            for i, text in enumerate("abcde"):
                stream.put(
                    RequestOutput(
                        request_id=RequestId("r"),
                        outputs=(CompletionOutput(index=0, token_ids=(i,), text=text),),
                        finished=text == "e",
                    )
                )
            assert stream.pending == 2
            assert stream.merged == 3
            output = stream.drain_nowait()
            assert output is not None
            assert output.outputs[0].text == "abcde"
            assert output.finished
            assert [o async for o in stream] == []

        asyncio.run(main())

    def test_a_merge_of_many_fragments_keeps_every_sequence_and_logprob(self) -> None:
        def piece(index: int, token: int, logprob: float | None = None) -> CompletionOutput:
            logprobs = (TokenLogprob(token, logprob),) if logprob is not None else None
            return CompletionOutput(
                index=index, token_ids=(token,), text=chr(97 + token), logprobs=logprobs
            )

        outputs = [
            RequestOutput(request_id=RequestId("r"), outputs=(piece(0, 0, -0.5), piece(1, 1))),
            RequestOutput(request_id=RequestId("r"), outputs=(piece(1, 2),)),
            RequestOutput(request_id=RequestId("r"), outputs=(piece(0, 3, -1.5),), finished=True),
        ]

        merged = merge_outputs(*outputs)

        first, second = merged.outputs
        assert (first.token_ids, first.text) == ((0, 3), "ad")
        assert first.logprobs is not None
        assert [entry.logprob for entry in first.logprobs] == [-0.5, -1.5]
        assert (second.token_ids, second.text, second.logprobs) == ((1, 2), "bc", None)
        assert merged.finished
        assert merge_outputs(outputs[0]) is outputs[0]

    def test_a_reader_far_behind_reads_its_backlog_in_order_one_by_one(self) -> None:
        async def main() -> None:
            stream = RequestStream(RequestId("r"), max_pending=3)
            for i in range(1000):
                stream.put(
                    RequestOutput(
                        request_id=RequestId("r"),
                        outputs=(CompletionOutput(index=0, token_ids=(i,), text=f"{i},"),),
                        finished=i == 999,
                    )
                )
            assert stream.pending == 3
            assert stream.merged == 997
            read = [output async for output in stream]
            assert len(read) == 3
            assert "".join(o.outputs[0].text for o in read) == "".join(f"{i}," for i in range(1000))
            assert read[-1].outputs[0].token_ids == tuple(range(2, 1000))
            assert read[-1].finished

        asyncio.run(main())

    def test_a_wake_returns_from_wait_without_an_output_and_is_used_up(self) -> None:
        async def main() -> None:
            stream = RequestStream(RequestId("r"))
            stream.wake()
            await asyncio.wait_for(stream.wait(), 1.0)
            assert stream.get_nowait() is None
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(stream.wait(), 0.05)  # the wake was used up
            stream.wake()
            stream.put(RequestOutput(request_id=RequestId("r"), finished=True))
            assert [o.finished async for o in stream] == [True]

        asyncio.run(main())

    def test_a_stream_ignores_outputs_after_its_final_one(self) -> None:
        stream = RequestStream(RequestId("r"))
        final = RequestOutput(request_id=RequestId("r"), finished=True)
        stream.put(final)
        stream.put(RequestOutput(request_id=RequestId("r")))

        assert stream.pending == 1
        assert stream.finished

    def test_close_wakes_waiting_readers_and_marks_stream_closed(self) -> None:
        async def main() -> None:
            stream_iter = RequestStream(RequestId("r1"))
            reader = asyncio.create_task(_collect(stream_iter))
            await asyncio.sleep(0.01)
            stream_iter.close()
            assert stream_iter.closed is True
            assert await asyncio.wait_for(reader, 0.5) == []

            stream_wait = RequestStream(RequestId("r2"))
            waiter = asyncio.create_task(stream_wait.wait())
            await asyncio.sleep(0.01)
            stream_wait.close()
            await asyncio.wait_for(waiter, 0.5)
            await asyncio.wait_for(stream_wait.wait(), 0.5)  # repeated wait never blocks
            assert stream_wait.drain_nowait() is None

        asyncio.run(main())

    def test_merge_outputs_preserves_prompt_token_ids_when_later_fragments_omit_it(self) -> None:
        prompt = (10, 20, 30, 40)
        first = RequestOutput(
            request_id=RequestId("r"),
            prompt_token_ids=prompt,
            outputs=(CompletionOutput(index=0, token_ids=(1,), text="a"),),
            finished=False,
        )
        second = RequestOutput(
            request_id=RequestId("r"),
            prompt_token_ids=None,
            outputs=(
                CompletionOutput(
                    index=0, token_ids=(2,), text="b", finish_reason=FinishReason.STOP
                ),
            ),
            finished=True,
            usage=Usage(prompt_tokens=4, completion_tokens=2),
        )

        merged = merge_outputs(first, second)

        assert merged.prompt_token_ids is prompt
        assert merged.outputs[0].text == "ab"
        assert merged.outputs[0].token_ids == (1, 2)
        assert merged.finished is True

    def test_merge_outputs_preserves_and_concatenates_token_ids_logprobs(self) -> None:
        lp1 = TokenLogprob(token_id=1, logprob=-0.2, rank=1, top=((65, -1.0), (66, -2.0)))
        lp2 = TokenLogprob(token_id=2, logprob=-0.3, rank=2, top=((65, -1.1), (66, -1.9)))
        first = RequestOutput(
            request_id=RequestId("r-lp"),
            prompt_token_ids=(1, 2),
            outputs=(
                CompletionOutput(
                    index=0,
                    token_ids=(1,),
                    text="a",
                    logprobs=(lp1,),
                    token_ids_logprobs=(lp1,),
                ),
            ),
            finished=False,
        )
        second = RequestOutput(
            request_id=RequestId("r-lp"),
            prompt_token_ids=None,
            outputs=(
                CompletionOutput(
                    index=0,
                    token_ids=(2,),
                    text="b",
                    logprobs=(lp2,),
                    token_ids_logprobs=(lp2,),
                ),
            ),
            finished=False,
        )
        tail = RequestOutput(
            request_id=RequestId("r-lp"),
            prompt_token_ids=None,
            outputs=(
                CompletionOutput(
                    index=0,
                    token_ids=(),
                    text="",
                    finish_reason=FinishReason.STOP,
                ),
            ),
            finished=True,
        )
        merged = merge_outputs(first, second, tail)
        assert merged.outputs[0].token_ids_logprobs == (lp1, lp2)
        assert merged.outputs[0].logprobs == (lp1, lp2)

    def test_end_to_end_logprob_token_ids_populates_field_across_stream_and_non_stream(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        from ayaka.engine.llm import LLM

        cfg = tiny_engine_config(checkpoint.directory)
        prompt = (BOS, *b"hello")
        with LLM.from_config(cfg, tokenizer=tiny_tokenizer()) as llm:
            # Non-stream with logprob_token_ids
            full = llm.generate(
                prompt,
                SamplingParams(
                    temperature=0.0, max_tokens=3, logprobs=2, logprob_token_ids=(65, 66)
                ),
            )
            assert isinstance(full, RequestOutput)
            comp = full.outputs[0]
            assert comp.logprobs is not None
            assert len(comp.logprobs) == 3
            assert comp.token_ids_logprobs is not None
            assert len(comp.token_ids_logprobs) == 3
            for entry in comp.token_ids_logprobs:
                assert [tok for tok, _ in entry.top] == [65, 66]

            # Stream with logprob_token_ids
            chunks = list(
                llm.stream(
                    prompt,
                    SamplingParams(
                        temperature=0.0, max_tokens=3, logprobs=2, logprob_token_ids=(65, 66)
                    ),
                )
            )
            streamed_entries = [
                entry for chunk in chunks for entry in (chunk.outputs[0].token_ids_logprobs or ())
            ]
            assert len(streamed_entries) == 3
            assert comp.token_ids_logprobs is not None
            for s_entry, c_entry in zip(streamed_entries, comp.token_ids_logprobs, strict=True):
                assert s_entry.token_id == c_entry.token_id
                assert s_entry.rank == c_entry.rank
                assert s_entry.decoded == c_entry.decoded
                assert s_entry.top_decoded == c_entry.top_decoded
                assert s_entry.logprob == pytest.approx(c_entry.logprob, abs=1e-4)
                assert [tok for tok, _ in s_entry.top] == [tok for tok, _ in c_entry.top]
                for (_, s_lp), (_, c_lp) in zip(s_entry.top, c_entry.top, strict=True):
                    assert s_lp == pytest.approx(c_lp, abs=1e-4)

            # Baseline: logprob_token_ids=None leaves token_ids_logprobs=None
            plain = llm.generate(
                prompt,
                SamplingParams(temperature=0.0, max_tokens=2, logprobs=2),
            )
            assert isinstance(plain, RequestOutput)
            assert plain.outputs[0].logprobs is not None
            assert plain.outputs[0].token_ids_logprobs is None


class TestStepGapMetric:
    def test_step_gap_records_consecutive_steps_and_resets_when_idle(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        async def body(llm: AsyncLLM) -> None:
            steps = 0
            real_step = llm.engine.step

            def counted_step() -> list[RequestOutput]:
                nonlocal steps
                outputs = real_step()
                # A cycle that only waited for the output thread runs no step.
                steps += llm.engine.ran_step
                return outputs

            llm.engine.step = counted_step  # type: ignore[method-assign]  # count engine steps
            first = await llm.add(_request("first", "x", 5))
            await _collect(first)
            count_after_first = llm.registry.get_sample_value("ayaka_engine_step_gap_seconds_count")
            assert steps >= 2
            assert count_after_first == float(steps - 1)

            # Wait while the engine is parked idle, then run a single-step request.
            await asyncio.sleep(0.06)
            before_idle_sum = llm.registry.get_sample_value("ayaka_engine_step_gap_seconds_sum")
            second = await llm.add(_request("second", "x", 1))
            await _collect(second)
            count_after_second = llm.registry.get_sample_value(
                "ayaka_engine_step_gap_seconds_count"
            )
            sum_after_second = llm.registry.get_sample_value("ayaka_engine_step_gap_seconds_sum")
            assert before_idle_sum is not None
            assert sum_after_second is not None
            assert count_after_second == count_after_first
            assert sum_after_second - before_idle_sum == 0.0

        _run(checkpoint, body)


def test_the_engine_does_not_wait_long_for_the_interpreter(checkpoint: TinyCheckpoint) -> None:
    """Back from the device, its thread stands still until the other threads let it run."""
    before = sys.getswitchinterval()

    async def serve() -> float:
        llm = AsyncLLM(
            build_engine(tiny_engine_config(checkpoint.directory), tokenizer=tiny_tokenizer())
        )
        llm.start()
        try:
            return sys.getswitchinterval()
        finally:
            await llm.shutdown()

    assert asyncio.run(serve()) <= 0.0005
    assert sys.getswitchinterval() == before
