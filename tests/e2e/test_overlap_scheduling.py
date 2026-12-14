"""End-to-end tests for multi-in-flight overlap scheduling through EngineCore and LLM."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from ayaka.core.params import SamplingParams
from ayaka.core.request import GenerateRequest
from ayaka.core.types import FinishReason, RequestId
from tokenizer_fakes import FakeTokenizer

torch: Any = pytest.importorskip("torch")

from ayaka.engine.llm import LLM  # noqa: E402
from tiny_model import (  # noqa: E402
    TinyCheckpoint,
    assert_cache_released,
    greedy_reference,
    prompt_ids,
    tiny_engine_config,
    tiny_tokenizer,
    write_tiny_gpt2,
)

if TYPE_CHECKING:
    from ayaka.core.outputs import RequestOutput

pytestmark = pytest.mark.unit

_FAKE = FakeTokenizer()
_PROMPTS = (
    "hello overlap",
    "The quick brown fox jumps over",
    "x",
    "a prompt longer than several kv cache blocks",
)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> TinyCheckpoint:
    return write_tiny_gpt2(tmp_path_factory.mktemp("e2e-overlap"))


def _build(checkpoint: TinyCheckpoint, **options: Any) -> LLM:
    return LLM.from_config(
        tiny_engine_config(checkpoint.directory, **options), tokenizer=tiny_tokenizer()
    )


def _greedy(max_tokens: int, **more: Any) -> SamplingParams:
    return SamplingParams(temperature=0.0, max_tokens=max_tokens, **more)


def _tokens(checkpoint: TinyCheckpoint, prompt: str, count: int) -> list[int]:
    return greedy_reference(checkpoint.state, checkpoint.config, prompt_ids(prompt), count)


def _text(tokens: list[int]) -> str:
    return _FAKE.decode(tokens, skip_special_tokens=True)


def _drain_all(llm: LLM) -> dict[RequestId, list[RequestOutput]]:
    seen: dict[RequestId, list[RequestOutput]] = {}
    while llm.engine.has_unfinished:
        for output in llm.engine.step():
            seen.setdefault(output.request_id, []).append(output)
    return seen


@pytest.mark.parametrize("max_in_flight", [1, 2, 3, 4])
def test_overlap_single_and_batched_greedy_parity(
    checkpoint: TinyCheckpoint, max_in_flight: int
) -> None:
    with _build(checkpoint, max_in_flight=max_in_flight, max_running=4) as llm:
        single = llm.generate("go overlap", _greedy(24))
        assert not isinstance(single, list)
        expected_single = _tokens(checkpoint, "go overlap", 24)
        assert single.outputs[0].token_ids == tuple(expected_single)
        assert single.outputs[0].text == _text(expected_single)
        assert single.outputs[0].finish_reason is FinishReason.LENGTH
        assert_cache_released(llm.engine)

        batched = llm.generate(list(_PROMPTS), [_greedy(6 + i * 3) for i in range(len(_PROMPTS))])
        assert isinstance(batched, list)
        for i, (prompt, out) in enumerate(zip(_PROMPTS, batched, strict=True)):
            expected = _tokens(checkpoint, prompt, 6 + i * 3)
            assert out.outputs[0].token_ids == tuple(expected), prompt
            assert out.outputs[0].finish_reason is FinishReason.LENGTH
        assert_cache_released(llm.engine)


@pytest.mark.parametrize("max_in_flight", [1, 2, 3])
def test_overlap_streaming_stop_token_and_stop_string_parity(
    checkpoint: TinyCheckpoint, max_in_flight: int
) -> None:
    by_id = _tokens(checkpoint, "stop by id", 14)
    stop_id = by_id[5]
    by_text = _tokens(checkpoint, "stop by text", 16)
    stop_text = _text(by_text)[4:8]

    with _build(checkpoint, max_in_flight=max_in_flight, max_running=4) as llm:
        llm.engine.add_request(
            GenerateRequest(
                request_id=RequestId("len"), prompt="stop by length", sampling=_greedy(9)
            ),
            stream=True,
        )
        llm.engine.add_request(
            GenerateRequest(
                request_id=RequestId("id"),
                prompt="stop by id",
                sampling=_greedy(14, stop_token_ids=frozenset({stop_id})),
            ),
            stream=True,
        )
        llm.engine.add_request(
            GenerateRequest(
                request_id=RequestId("str"),
                prompt="stop by text",
                sampling=_greedy(16, stop=(stop_text,)),
            ),
            stream=True,
        )
        llm.engine.add_request(
            GenerateRequest(request_id=RequestId("one"), prompt="stop by one", sampling=_greedy(1)),
            stream=True,
        )

        seen = _drain_all(llm)

        len_tokens = [t for c in seen[RequestId("len")] for t in c.outputs[0].token_ids]
        assert len_tokens == _tokens(checkpoint, "stop by length", 9)
        assert seen[RequestId("len")][-1].outputs[0].finish_reason is FinishReason.LENGTH

        id_tokens = [t for c in seen[RequestId("id")] for t in c.outputs[0].token_ids]
        cut = by_id.index(stop_id) + 1
        assert id_tokens == by_id[:cut]
        assert seen[RequestId("id")][-1].outputs[0].finish_reason is FinishReason.STOP

        str_text = "".join(c.outputs[0].text for c in seen[RequestId("str")])
        at = _text(by_text).index(stop_text)
        assert str_text == _text(by_text)[:at]
        assert seen[RequestId("str")][-1].outputs[0].finish_reason is FinishReason.STOP

        one_tokens = [t for c in seen[RequestId("one")] for t in c.outputs[0].token_ids]
        assert one_tokens == _tokens(checkpoint, "stop by one", 1)
        assert_cache_released(llm.engine)


@pytest.mark.parametrize("max_in_flight", [2, 3])
def test_overlap_mid_flight_abort_and_kv_resize_preserves_outputs(
    checkpoint: TinyCheckpoint, max_in_flight: int
) -> None:
    with _build(checkpoint, max_in_flight=max_in_flight, num_blocks=96, max_running=4) as llm:
        engine = llm.engine
        engine.add_request(
            GenerateRequest(
                request_id=RequestId("keep"), prompt="keep going", sampling=_greedy(16)
            ),
            stream=True,
        )
        engine.add_request(
            GenerateRequest(
                request_id=RequestId("drop"), prompt="cancel me soon", sampling=_greedy(16)
            ),
            stream=True,
        )

        collected: dict[RequestId, list[RequestOutput]] = {}
        observed_in_flight = False
        resized = False
        aborted = False

        while engine.has_unfinished:
            for out in engine.step():
                collected.setdefault(out.request_id, []).append(out)
            if engine.num_in_flight > 0:
                observed_in_flight = True
                if not aborted:
                    assert engine.abort(RequestId("drop"))
                    aborted = True
                elif not resized:
                    # Resizing while overlapped steps are pending must auto-drain safely.
                    engine.resize_kv_pool(80)
                    assert engine.num_in_flight == 0
                    resized = True

        assert observed_in_flight
        assert aborted
        assert resized
        keep_tokens = [t for c in collected[RequestId("keep")] for t in c.outputs[0].token_ids]
        assert keep_tokens == _tokens(checkpoint, "keep going", 16)
        assert collected[RequestId("keep")][-1].outputs[0].finish_reason is FinishReason.LENGTH
        assert collected[RequestId("drop")][-1].outputs[0].finish_reason is FinishReason.CANCELLED
        assert_cache_released(engine)


@pytest.mark.parametrize("max_in_flight", [2, 3])
def test_overlap_penalty_barrier_matches_sync_exactly(
    checkpoint: TinyCheckpoint, max_in_flight: int
) -> None:
    params = _greedy(12, repetition_penalty=1.35, presence_penalty=0.2)
    with _build(checkpoint, max_in_flight=1) as sync_llm:
        sync_out = sync_llm.generate("repeat repeat repeat", params)
        assert not isinstance(sync_out, list)
        expected = sync_out.outputs[0].token_ids

    with _build(checkpoint, max_in_flight=max_in_flight) as ov_llm:
        ov_out = ov_llm.generate("repeat repeat repeat", params)
        assert not isinstance(ov_out, list)
        assert ov_out.outputs[0].token_ids == expected
        assert_cache_released(ov_llm.engine)


def test_overlap_drain_and_oom_recovery(checkpoint: TinyCheckpoint) -> None:
    with _build(checkpoint, max_in_flight=3, max_running=4) as llm:
        engine = llm.engine
        engine.add_request(
            GenerateRequest(request_id=RequestId("a"), prompt="alpha", sampling=_greedy(10)),
            stream=True,
        )
        engine.add_request(
            GenerateRequest(request_id=RequestId("b"), prompt="beta", sampling=_greedy(10)),
            stream=True,
        )

        collected: dict[RequestId, list[RequestOutput]] = {}
        # Step until overlap pipeline has pending work, then inject one OOM on the next launch.
        runner = engine.runner
        real_forward_logits = runner._forward_logits
        oom_fired = False

        def flaky_forward_logits(step: Any, inputs: Any) -> Any:
            nonlocal oom_fired
            if not oom_fired and engine.scheduler.num_in_flight >= 2:
                oom_fired = True
                raise torch.OutOfMemoryError("simulated overlap OOM")
            return real_forward_logits(step, inputs)

        runner._forward_logits = flaky_forward_logits  # type: ignore[method-assign]
        try:
            while engine.has_unfinished:
                for out in engine.step():
                    collected.setdefault(out.request_id, []).append(out)
            # Explicit drain on idle engine is a clean no-op.
            assert engine.drain() == []
        finally:
            runner._forward_logits = real_forward_logits  # type: ignore[method-assign]

        assert oom_fired
        tok_a = [t for c in collected[RequestId("a")] for t in c.outputs[0].token_ids]
        tok_b = [t for c in collected[RequestId("b")] for t in c.outputs[0].token_ids]
        assert tok_a == _tokens(checkpoint, "alpha", 10)
        assert tok_b == _tokens(checkpoint, "beta", 10)
        assert_cache_released(engine)
