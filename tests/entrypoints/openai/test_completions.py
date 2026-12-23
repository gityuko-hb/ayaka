"""``/v1/completions`` over HTTP: several prompts, ``echo``, ``best_of``, limits and stream chunks.

The tiny GPT-2 answers wherever its real numbers matter (an answer must be what the same prompt
gets alone); a fake engine answers where the test needs a prompt to fail or to hang.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest

pytest.importorskip("torch")
pytest.importorskip("aiohttp")

from ayaka.core.errors import OverloadedError
from ayaka.core.types import FinishReason
from ayaka.entrypoints.parsers.output import OutputFormat
from fake_engine import script
from serving_support import read_sse, serve
from tiny_model import TinyCheckpoint, write_tiny_gpt2

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from aiohttp.test_utils import TestClient

    from ayaka.entrypoints.server.serving import Serving

pytestmark = pytest.mark.unit

type Client = TestClient[Any, Any]
type Body = Callable[[Client, Serving, Any], Awaitable[None]]

_PATH = "/v1/completions"
_GREEDY: dict[str, Any] = {"temperature": 0, "max_tokens": 5, "ignore_eos": True}
# top_k keeps the draws among the printable tokens the fixture favours, which the tokenizer decodes.
_SAMPLED: dict[str, Any] = {
    "temperature": 1.0,
    "top_k": 4,
    "seed": 5,
    "max_tokens": 6,
    "min_tokens": 6,
}
_PROMPTS: list[Any] = ["once upon", [104, 105], "hey"]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> TinyCheckpoint:
    return write_tiny_gpt2(tmp_path_factory.mktemp("tiny-gpt2"))


def _run(checkpoint: TinyCheckpoint, body: Body, **options: Any) -> None:
    async def main() -> None:
        async with serve(checkpoint.directory, **options) as (client, serving, llm):
            await body(client, serving, llm)

    asyncio.run(main())


async def _whole(client: Client, **request: Any) -> dict[str, Any]:
    response = await client.post(_PATH, json=request)
    answer = await response.json()
    assert response.status == 200, answer
    return answer


async def _chunks(client: Client, **request: Any) -> list[dict[str, Any]]:
    """The JSON chunks of a stream, which must end with one ``[DONE]``."""
    frames = await read_sse(await client.post(_PATH, json={**request, "stream": True}))
    assert [data for _, data in frames].count("[DONE]") == 1
    assert frames[-1][1] == "[DONE]"
    return [data for _, data in frames[:-1]]


async def _refused(client: Client, **request: Any) -> dict[str, Any]:
    response = await client.post(_PATH, json=request)
    assert response.status == 400
    return (await response.json())["error"]


def _texts(chunks: list[dict[str, Any]]) -> dict[int, str]:
    texts: dict[int, str] = {}
    for chunk in chunks:
        for choice in chunk["choices"]:
            texts[choice["index"]] = texts.get(choice["index"], "") + choice["text"]
    return texts


def _gauge(serving: Serving, name: str, **labels: str) -> float:
    return serving.metrics.registry.get_sample_value(name, labels) or 0.0


class TestMaxTokens:
    @pytest.mark.parametrize("request_body", [{}, {"max_tokens": None}], ids=["absent", "null"])
    def test_the_default_is_the_16_tokens_of_the_specification(
        self, checkpoint: TinyCheckpoint, request_body: dict[str, Any]
    ) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            answer = await _whole(
                client, prompt="hi", temperature=0, ignore_eos=True, **request_body
            )

            assert answer["usage"]["completion_tokens"] == 16
            assert answer["choices"][0]["finish_reason"] == "length"

        _run(checkpoint, body)

    def test_zero_returns_no_generated_text(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            request = {"prompt": "hey", "temperature": 0, "max_tokens": 0}
            whole = await _whole(client, **request, logprobs=1)
            chunks = await _chunks(client, **request, stream_options={"include_usage": True})

            assert whole["choices"] == [
                {"index": 0, "text": "", "logprobs": None, "finish_reason": "length"}
            ]
            assert whole["usage"]["completion_tokens"] == 0
            assert whole["usage"]["total_tokens"] == whole["usage"]["prompt_tokens"]
            assert _texts(chunks) == {0: ""}
            assert chunks[-1]["usage"]["completion_tokens"] == 0

        _run(checkpoint, body)

    def test_a_negative_limit_names_the_field(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            assert (await _refused(client, prompt="hi", max_tokens=-1))["param"] == "max_tokens"

        _run(checkpoint, body)


class TestSeveralPrompts:
    def test_each_prompt_gets_the_answer_it_gets_alone(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, serving: Serving, _: Any) -> None:
            alone = [await _whole(client, prompt=prompt, **_GREEDY) for prompt in _PROMPTS]
            before = _gauge(serving, "ayaka_requests_finished_total", outcome="stop")
            together = await _whole(client, prompt=_PROMPTS, **_GREEDY)

            assert [c["index"] for c in together["choices"]] == [0, 1, 2]
            assert [c["text"] for c in together["choices"]] == [
                answer["choices"][0]["text"] for answer in alone
            ]
            for count in ("prompt_tokens", "completion_tokens", "total_tokens"):
                assert together["usage"][count] == sum(answer["usage"][count] for answer in alone)
            # One request of the client, however many the engine ran.
            after = _gauge(serving, "ayaka_requests_finished_total", outcome="stop")
            assert after - before == 1
            assert _gauge(serving, "ayaka_requests_running") == 0

        _run(checkpoint, body)

    def test_the_choices_of_a_prompt_are_next_to_each_other(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            alone = [await _whole(client, prompt=p, n=2, **_SAMPLED) for p in ("once upon", "hey")]
            together = await _whole(client, prompt=["once upon", "hey"], n=2, **_SAMPLED)

            assert [c["index"] for c in together["choices"]] == [0, 1, 2, 3]
            assert [c["text"] for c in together["choices"]] == [
                choice["text"] for answer in alone for choice in answer["choices"]
            ]

        _run(checkpoint, body)

    def test_a_stream_matches_the_whole_answer(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            whole = await _whole(client, prompt=_PROMPTS, **_GREEDY)
            chunks = await _chunks(
                client, prompt=_PROMPTS, stream_options={"include_usage": True}, **_GREEDY
            )

            assert _texts(chunks) == {c["index"]: c["text"] for c in whole["choices"]}
            finishes = [c for chunk in chunks for c in chunk["choices"] if c["finish_reason"]]
            assert sorted(c["index"] for c in finishes) == [0, 1, 2]
            usages = [chunk for chunk in chunks if "usage" in chunk]
            assert usages == [chunks[-1]]
            assert usages[0]["choices"] == []
            assert usages[0]["usage"]["completion_tokens"] == 15

        _run(checkpoint, body)

    @pytest.mark.parametrize(
        ("prompt", "param"),
        [
            ([], "prompt"),
            (["a", ""], "prompt[1]"),
            ([[1], []], "prompt[1]"),
            ([[1], [True]], "prompt[1]"),
            ([1, "a"], "prompt"),
            (["a"] * 2049, "prompt"),
        ],
        ids=["empty", "empty text", "empty ids", "not ids", "ids and text", "too many"],
    )
    def test_a_malformed_prompt_is_named(
        self, checkpoint: TinyCheckpoint, prompt: Any, param: str
    ) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            assert (await _refused(client, prompt=prompt))["param"] == param

        _run(checkpoint, body)

    @pytest.mark.parametrize("reason", [FinishReason.ERROR, FinishReason.TIMEOUT])
    @pytest.mark.parametrize("stream", [False, True])
    def test_a_prompt_that_fails_ends_the_answer_and_cancels_the_others(
        self, checkpoint: TinyCheckpoint, reason: FinishReason, stream: bool
    ) -> None:
        async def body(client: Client, serving: Serving, llm: Any) -> None:
            async with asyncio.timeout(10):  # the first prompt never ends by itself
                response = await client.post(_PATH, json={"prompt": ["a", "b"], "stream": stream})
                if stream:
                    frames = await read_sse(response)
                    assert "error" in frames[-2][1]
                    assert frames[-1][1] == "[DONE]"
                else:
                    assert response.status >= 500
                    assert "error" in await response.json()
            assert llm.aborted == [llm.requests[0].request_id]
            assert _gauge(serving, "ayaka_requests_running") == 0

        hangs = script("a", "b")[:1]
        _run(checkpoint, body, scripts=[hangs, script("x", reason=reason)])

    def test_a_prompt_refused_at_admission_cancels_the_ones_before_it(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        async def body(client: Client, serving: Serving, llm: Any) -> None:
            response = await client.post(_PATH, json={"prompt": ["a", "b"]})

            assert response.status == 429
            assert llm.aborted == [llm.requests[0].request_id]
            assert _gauge(serving, "ayaka_requests_running") == 0

        hangs = script("a", "b")[:1]
        _run(checkpoint, body, scripts=[hangs, OverloadedError("the waiting queue is full")])

    def test_a_client_that_leaves_cancels_every_prompt(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, serving: Serving, llm: Any) -> None:
            response = await client.post(_PATH, json={"prompt": ["a", "b"], "stream": True})
            await response.content.readany()
            assert len(llm.requests) == 2
            response.close()

            async with asyncio.timeout(10):
                while _gauge(serving, "ayaka_requests_running"):  # noqa: ASYNC110
                    await asyncio.sleep(0.01)
            assert sorted(llm.aborted) == sorted(r.request_id for r in llm.requests)

        hangs = script("a", "b")[:1]
        _run(checkpoint, body, scripts=[hangs, hangs])

    def test_an_engine_that_dies_ends_the_stream_with_an_error(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        async def body(client: Client, _: Serving, llm: Any) -> None:
            sent = asyncio.ensure_future(
                client.post(_PATH, json={"prompt": ["a", "b"], "stream": True})
            )
            async with asyncio.timeout(10):
                while len(llm.requests) < 2:  # noqa: ASYNC110
                    await asyncio.sleep(0.01)
            llm.die()

            frames = await read_sse(await sent)
            assert "error" in frames[-2][1]
            assert frames[-1][1] == "[DONE]"

        hangs = script("a", "b")[:1]
        _run(checkpoint, body, scripts=[hangs, hangs])


class TestEcho:
    def test_each_choice_starts_with_its_prompt(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            plain = await _whole(client, prompt=_PROMPTS, n=2, **_SAMPLED)
            echoed = await _whole(client, prompt=_PROMPTS, n=2, echo=True, **_SAMPLED)
            chunks = await _chunks(client, prompt=_PROMPTS, n=2, echo=True, **_SAMPLED)

            prompts = ["once upon", "once upon", "hi", "hi", "hey", "hey"]
            expected = [
                prompt + choice["text"]
                for prompt, choice in zip(prompts, plain["choices"], strict=True)
            ]
            assert [c["text"] for c in echoed["choices"]] == expected
            assert _texts(chunks) == dict(enumerate(expected))
            assert echoed["usage"]["completion_tokens"] == plain["usage"]["completion_tokens"]

        _run(checkpoint, body)

    def test_the_logprobs_cover_the_prompt(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            request = {"temperature": 0, "max_tokens": 1, "logprobs": 1}
            answer = await _whole(client, prompt=["hey you", [104]], echo=True, **request)
            asked = await _whole(client, prompt="hey you", prompt_logprobs=1, **request)

            assert "prompt_logprobs" not in answer
            text, one = answer["choices"]
            logprobs = text["logprobs"]
            assert logprobs["tokens"][0] == "<s>"  # the tokenizer added it; the text has none
            assert logprobs["token_logprobs"][0] is None
            assert logprobs["top_logprobs"][0] is None
            for token, offset in zip(
                logprobs["tokens"][1:], logprobs["text_offset"][1:], strict=True
            ):
                assert text["text"][offset : offset + len(token)] == token
            prompt = [
                next(entry["logprob"] for entry in item.values() if entry["decoded_token"] == token)
                for token, item in zip(
                    logprobs["tokens"][1:-1], asked["prompt_logprobs"][1:], strict=True
                )
            ]
            assert logprobs["token_logprobs"][1:-1] == pytest.approx(prompt, abs=1e-5)
            # How evaluation harnesses score a continuation: the token must be in its alternatives.
            for token, logprob, top in zip(
                logprobs["tokens"][1:],
                logprobs["token_logprobs"][1:],
                logprobs["top_logprobs"][1:],
                strict=True,
            ):
                assert top[token] == logprob
                assert max(top.values()) >= logprob
            assert one["logprobs"]["tokens"][0] == "h"  # one token, so nothing before it to score
            assert one["logprobs"]["token_logprobs"][0] is None
            assert one["logprobs"]["text_offset"] == [0, 1]

        _run(checkpoint, body)

    def test_a_prompt_is_scored_without_generating(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            answer = await _whole(
                client, prompt="hey", echo=True, logprobs=0, max_tokens=0, temperature=0
            )

            assert answer["choices"][0]["text"] == "hey"
            assert answer["choices"][0]["logprobs"]["tokens"] == ["<s>", "h", "e", "y"]

        _run(checkpoint, body)

    def test_what_a_request_cannot_combine_is_refused(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            streamed = await _refused(client, prompt="a", echo=True, logprobs=1, stream=True)
            twice = await _refused(client, prompt="a", echo=True, logprobs=1, prompt_logprobs=1)
            several = await _refused(client, prompt=["a", "b"], prompt_logprobs=1)

            assert streamed["param"] == "echo"
            assert twice["param"] == several["param"] == "prompt_logprobs"

        _run(checkpoint, body)


class TestBestOf:
    def test_the_likeliest_candidates_are_returned(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            drawn = await _whole(client, prompt="once upon", n=4, logprobs=0, **_SAMPLED)
            best = await _whole(client, prompt="once upon", n=2, best_of=4, **_SAMPLED)

            def mean(choice: dict[str, Any]) -> float:
                values = choice["logprobs"]["token_logprobs"]
                return sum(values) / len(values)

            ranked = sorted(drawn["choices"], key=mean, reverse=True)
            assert mean(ranked[1]) > mean(ranked[2])  # the ranking has something to decide
            assert [c["text"] for c in best["choices"]] == [c["text"] for c in ranked[:2]]
            assert [c["index"] for c in best["choices"]] == [0, 1]
            assert all(c["logprobs"] is None for c in best["choices"])  # nobody asked for them
            assert best["usage"]["completion_tokens"] == 24  # every candidate was generated

        _run(checkpoint, body)

    def test_each_prompt_keeps_its_own_best(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            prompts = ["once upon", "hey"]
            alone = [await _whole(client, prompt=p, best_of=3, **_SAMPLED) for p in prompts]
            together = await _whole(client, prompt=prompts, best_of=3, **_SAMPLED)

            assert [c["text"] for c in together["choices"]] == [
                answer["choices"][0]["text"] for answer in alone
            ]

        _run(checkpoint, body)

    def test_greedy_candidates_are_one(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            plain = await _whole(client, prompt="once upon", **_GREEDY)
            best = await _whole(client, prompt="once upon", best_of=3, **_GREEDY)

            assert best["choices"] == plain["choices"]

        _run(checkpoint, body)

    def test_too_few_candidates_and_a_stream_are_refused(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            for request in ({"n": 2, "best_of": 1}, {"best_of": 0}, {"best_of": 2, "stream": True}):
                assert (await _refused(client, prompt="a", **request))["param"] == "best_of"

        _run(checkpoint, body)


class TestLogprobs:
    def test_streamed_logprobs_equal_the_whole_answer(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            request = {"prompt": ["once upon", "hey"], "logprobs": 1, **_SAMPLED}
            whole = await _whole(client, **request)
            chunks = await _chunks(client, **request)

            for choice in whole["choices"]:
                pieces = [
                    c["logprobs"]
                    for chunk in chunks
                    for c in chunk["choices"]
                    if c["index"] == choice["index"] and c["logprobs"]
                ]
                for field in ("tokens", "text_offset"):
                    assert [v for piece in pieces for v in piece[field]] == (
                        choice["logprobs"][field]
                    )

        _run(checkpoint, body)

    def test_a_sampled_token_is_among_its_alternatives(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            answer = await _whole(client, prompt="once upon", logprobs=1, **_SAMPLED)

            logprobs = answer["choices"][0]["logprobs"]
            for token, logprob, top in zip(
                logprobs["tokens"],
                logprobs["token_logprobs"],
                logprobs["top_logprobs"],
                strict=True,
            ):
                assert top[token] == logprob
            assert any(len(top) == 2 for top in logprobs["top_logprobs"])  # not always the best

        _run(checkpoint, body)


def test_the_usage_of_one_choice_is_a_chunk_of_its_own(checkpoint: TinyCheckpoint) -> None:
    async def body(client: Client, _: Serving, __: Any) -> None:
        chunks = await _chunks(
            client, prompt="hi", stream_options={"include_usage": True}, **_GREEDY
        )

        assert chunks[-1]["choices"] == []
        assert chunks[-1]["usage"]["completion_tokens"] == 5
        assert all("usage" not in chunk for chunk in chunks[:-1])
        assert chunks[-2]["choices"][0]["finish_reason"] == "length"

    _run(checkpoint, body)


def test_the_text_is_what_the_model_wrote(checkpoint: TinyCheckpoint) -> None:
    """A raw completion keeps the reasoning markers: the client has nothing else to split on."""
    written = "<think>so</think>yes"

    async def body(client: Client, _: Serving, __: Any) -> None:
        whole = await _whole(client, prompt="hi")
        chunks = await _chunks(client, prompt="hi")

        assert whole["choices"][0]["text"] == written
        assert _texts(chunks) == {0: written}

    _run(
        checkpoint,
        body,
        output_format=OutputFormat.resolve(reasoning="think"),
        scripts=[script("<think>so", "</think>yes")] * 2,
    )


@pytest.mark.parametrize("field", ["response_format", "guided_regex", "guided_choice"])
def test_structured_output_is_refused_not_ignored(checkpoint: TinyCheckpoint, field: str) -> None:
    async def body(client: Client, _: Serving, __: Any) -> None:
        assert (await _refused(client, prompt="hi", **{field: "a+"}))["param"] == field

    _run(checkpoint, body)
