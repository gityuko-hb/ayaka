"""``async_scheduling`` on the tiny GPT-2: planning a step ahead changes no output.

The same requests run with asynchronous scheduling on and off, and everything a caller sees must
match: tokens, text, finish and stop reasons, usage. The mix covers greedy and seeded sampling,
``n > 1``, a stop token, a stop string, logprobs, a request with a penalty (which may not run ahead
and so holds every step it is in to the synchronous path) and a request that arrives mid-run. Every
run must also give back every KV block, including those of requests that ended at a stop token
while the step planned ahead still used them.

On the CPU the device work is synchronous, so these tests check the bookkeeping, not the overlap;
the CUDA graph path is checked by the ``gpu`` test at the end.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.speculative import SpeculativeConfig  # noqa: E402
from ayaka.core.params import SamplingParams  # noqa: E402
from ayaka.core.request import GenerateRequest  # noqa: E402
from ayaka.core.types import FinishReason, RequestId  # noqa: E402
from ayaka.engine.build import build_engine  # noqa: E402
from ayaka.scheduler.step import placeholder_row  # noqa: E402
from tiny_model import (  # noqa: E402  # needs the importorskip above
    TinyCheckpoint,
    greedy_reference,
    prompt_ids,
    tiny_engine_config,
    tiny_tokenizer,
    write_tiny_gpt2,
)

if TYPE_CHECKING:
    from ayaka.configs.engine import EngineConfig
    from ayaka.engine.core import EngineCore
    from ayaka.execution.pipeline import LaunchedStep
    from ayaka.scheduler.step import StepInput

pytestmark = pytest.mark.unit

_PROMPT = "Hello there"


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> TinyCheckpoint:
    return write_tiny_gpt2(tmp_path_factory.mktemp("tiny-gpt2"))


def _request(name: str, prompt: str, count: int, **sampling: Any) -> GenerateRequest:
    options: dict[str, Any] = {"temperature": 0.0, "ignore_eos": True, **sampling}
    return GenerateRequest(
        request_id=RequestId(name),
        prompt=prompt,
        sampling=SamplingParams(max_tokens=count, **options),
    )


type Seen = dict[str, tuple[list[int], str, list[tuple[int, Any, Any]], int]]


def _drive(
    engine: EngineCore,
    requests: list[GenerateRequest],
    *,
    late: list[GenerateRequest] = (),  # type: ignore[assignment]  # an empty default, never mutated
    late_at: int = 3,
) -> Seen:
    """Run the requests to the end and return what a caller sees of each."""
    tokens: dict[str, list[int]] = {}
    texts: dict[str, dict[int, str]] = {}
    finals: dict[str, tuple[list[tuple[int, Any, Any]], int]] = {}
    for request in requests:
        engine.add_request(request, stream=True)
    cycles = 0
    while engine.has_unfinished:
        if cycles == late_at:
            for request in late:
                engine.add_request(request, stream=True)
        cycles += 1
        for output in engine.step():
            name = str(output.request_id)
            for completion in output.outputs:
                tokens.setdefault(name, []).extend(completion.token_ids)
                parts = texts.setdefault(name, {})
                parts[completion.index] = parts.get(completion.index, "") + completion.text
            if output.finished:
                reasons = sorted(
                    (c.index, c.finish_reason, c.stop_reason)
                    for c in output.outputs
                    if c.finish_reason is not None
                )
                finals[name] = (reasons, output.usage.completion_tokens)
    return {
        name: (
            tokens.get(name, []),
            "|".join(texts.get(name, {}).values()),
            *finals[name],
        )
        for name in finals
    }


def _engine(config: EngineConfig) -> tuple[EngineCore, list[int]]:
    """The engine, and how many launched steps took a placeholder token (ran ahead)."""
    engine = build_engine(config, tokenizer=tiny_tokenizer())
    ahead: list[int] = [0]
    launch = engine.runner.launch

    def counting(step: StepInput) -> LaunchedStep:
        if any(known and placeholder_row(known[0]) is not None for known in step.tokens):
            ahead[0] += 1
        return launch(step)

    engine.runner.launch = counting  # type: ignore[method-assign]  # count the steps run ahead
    return engine, ahead


def _both(
    checkpoint: TinyCheckpoint,
    requests: list[GenerateRequest],
    late: list[GenerateRequest] = (),  # type: ignore[assignment]  # an empty default, never mutated
) -> tuple[Seen, Seen, int]:
    seen: list[Seen] = []
    ahead = 0
    for flag in (False, True):
        config = tiny_engine_config(checkpoint.directory, async_scheduling=flag)
        engine, counter = _engine(config)
        free = engine.kv.free_counts
        try:
            seen.append(_drive(engine, requests, late=late))
            assert engine.kv.free_counts == free, "a KV block was not given back"
            assert engine.scheduler.num_awaiting_release == 0
            assert not engine.scheduler.in_flight
        finally:
            engine.shutdown()
        if flag:
            ahead = counter[0]
    return seen[0], seen[1], ahead


def _greedy(checkpoint: TinyCheckpoint, count: int) -> list[int]:
    return greedy_reference(checkpoint.state, checkpoint.config, prompt_ids(_PROMPT), count)


class TestSameOutputs:
    def test_greedy_and_seeded_requests(self, checkpoint: TinyCheckpoint) -> None:
        requests = [
            _request("greedy", _PROMPT, 20),
            _request("seeded", "Another prompt", 15, temperature=1.0, seed=7),
            _request("pair", "x", 9, temperature=0.8, seed=3, n=2),
        ]

        without, with_ahead, ahead = _both(checkpoint, requests)

        assert with_ahead == without
        assert without["greedy"][0] == _greedy(checkpoint, 20)
        assert ahead > 0

    def test_a_stop_token_ends_the_request_at_the_same_token(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        reference = _greedy(checkpoint, 12)
        stop = reference[5]
        cut = reference[: reference.index(stop) + 1]
        requests = [
            _request("stopper", _PROMPT, 12, stop_token_ids=frozenset({stop})),
            _request("other", "keeps going", 16),
        ]

        without, with_ahead, ahead = _both(checkpoint, requests)

        assert with_ahead == without
        assert with_ahead["stopper"][0] == cut
        assert with_ahead["stopper"][2] == [(0, FinishReason.STOP, stop)]
        assert ahead > 0

    def test_a_stop_string_cuts_the_same_text(self, checkpoint: TinyCheckpoint) -> None:
        engine = build_engine(tiny_engine_config(checkpoint.directory), tokenizer=tiny_tokenizer())
        try:
            text = _drive(engine, [_request("plain", _PROMPT, 14)])["plain"][1]
        finally:
            engine.shutdown()
        stop = text[6:8]
        requests = [_request("cut", _PROMPT, 14, stop=(stop,)), _request("other", "y", 14)]

        without, with_ahead, _ = _both(checkpoint, requests)

        assert with_ahead == without
        assert with_ahead["cut"][2] == [(0, FinishReason.STOP, stop)]

    def test_logprobs_a_penalty_and_a_late_request(self, checkpoint: TinyCheckpoint) -> None:
        requests = [
            _request("logprobs", _PROMPT, 10, logprobs=2),
            _request("penalty", "penalised", 3, presence_penalty=0.7),
        ]
        late = [_request("late", "arrives later", 8), _request("late-greedy", _PROMPT, 6)]

        without, with_ahead, ahead = _both(checkpoint, requests, late)

        assert with_ahead == without
        assert set(with_ahead) == {"logprobs", "penalty", "late", "late-greedy"}
        assert ahead > 0

    def test_lengths_end_where_they_would(self, checkpoint: TinyCheckpoint) -> None:
        requests = [_request(f"r{count}", _PROMPT, count) for count in (1, 2, 3, 7)]

        without, with_ahead, _ = _both(checkpoint, requests)

        assert with_ahead == without
        for count in (1, 2, 3, 7):
            assert with_ahead[f"r{count}"][2] == [(0, FinishReason.LENGTH, None)]
            assert with_ahead[f"r{count}"][3] == count


class TestAbort:
    def test_a_cancelled_request_frees_its_kv_and_the_others_continue(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        config = tiny_engine_config(checkpoint.directory, async_scheduling=True)
        engine, ahead = _engine(config)
        free = engine.kv.free_counts
        try:
            engine.add_request(_request("cancel", _PROMPT, 30), stream=True)
            engine.add_request(_request("keep", "another", 12), stream=True)
            finished: dict[str, Any] = {}
            cycles = 0
            while engine.has_unfinished:
                cycles += 1
                if cycles == 6:
                    assert engine.abort(RequestId("cancel"))
                for output in engine.step():
                    if output.finished:
                        finished[str(output.request_id)] = output.outputs[0].finish_reason
            assert finished == {"cancel": FinishReason.CANCELLED, "keep": FinishReason.LENGTH}
            assert engine.kv.free_counts == free
            assert ahead[0] > 0
        finally:
            engine.shutdown()


@pytest.mark.parametrize("method", ["lookup", "suffix", "token_recycling"])
def test_speculative_overlap(checkpoint: TinyCheckpoint, method: Any) -> None:
    config = tiny_engine_config(checkpoint.directory, async_scheduling=True, mixed_batches=True)
    spec = SpeculativeConfig(enabled=True, method=method, controller="fixed", fixed_k=3)
    engine, ahead = _engine(replace(config, speculative=spec))
    try:
        results = _drive(engine, [_request("one", _PROMPT, 24)])
        assert results["one"][0] == _greedy(checkpoint, 24)
        assert ahead[0] > 0
        assert engine.runner.proposer is not None
    finally:
        engine.shutdown()


@pytest.mark.gpu
def test_graph_steps_planned_ahead_match_on_a_gpu(checkpoint: TinyCheckpoint) -> None:
    """With CUDA graphs, steps planned ahead read their tokens on the device and match."""
    from ayaka.configs.device import DeviceConfig
    from ayaka.utils.dtypes import DType

    seen: list[Seen] = []
    for flag in (False, True):
        config = tiny_engine_config(checkpoint.directory, async_scheduling=flag)
        config = replace(config, device=DeviceConfig(device="cuda", dtype=DType.FP32))
        engine, _ = _engine(config)
        try:
            seen.append(
                _drive(
                    engine,
                    [
                        _request("greedy", _PROMPT, 24),
                        _request("seeded", "seeded", 16, temperature=1.0, seed=11),
                    ],
                )
            )
        finally:
            engine.shutdown()

    assert seen[1] == seen[0]


def test_the_server_path_with_the_output_thread_gets_the_same_outputs(
    checkpoint: TinyCheckpoint,
) -> None:
    """``AsyncLLM`` (engine thread, output thread) with steps planned ahead and without."""
    import asyncio

    from ayaka.engine.async_llm import AsyncLLM

    async def whole(llm: AsyncLLM, request: GenerateRequest) -> tuple[list[int], str, Any]:
        outputs = [output async for output in await llm.add(request)]
        ids = [token for output in outputs for c in output.outputs for token in c.token_ids]
        text = "".join(c.text for output in outputs for c in output.outputs)
        last = outputs[-1].outputs[0]
        return ids, text, (last.finish_reason, last.stop_reason)

    def run(flag: bool) -> list[Any]:
        config = tiny_engine_config(checkpoint.directory, async_scheduling=flag)
        llm = AsyncLLM(build_engine(config, tokenizer=tiny_tokenizer()), output_thread=True)

        async def main() -> list[Any]:
            llm.start()
            try:
                requests = [
                    _request("a", _PROMPT, 18),
                    _request("b", "second", 12, temperature=1.0, seed=5),
                    _request("c", _PROMPT, 14, stop=("lo",)),
                ]
                return list(await asyncio.gather(*(whole(llm, r) for r in requests)))
            finally:
                await llm.shutdown(0.0)

        return asyncio.run(main())

    assert run(True) == run(False)
