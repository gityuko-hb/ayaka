"""Over HTTP on the tiny GPT-2: ``/tokenize``, ``/detokenize``, the request priority, and the
logprobs and extension sampling fields of the Responses and Messages endpoints."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest

pytest.importorskip("torch")
pytest.importorskip("aiohttp")

from serving_support import read_sse, script, serve
from tiny_model import TinyCheckpoint, write_tiny_gpt2

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from aiohttp.test_utils import TestClient

    from ayaka.entrypoints.server.serving import Serving

pytestmark = pytest.mark.unit

type Client = TestClient[Any, Any]
_USER = [{"role": "user", "content": "hello"}]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> TinyCheckpoint:
    return write_tiny_gpt2(tmp_path_factory.mktemp("tiny-gpt2"))


def _run(
    checkpoint: TinyCheckpoint,
    body: Callable[[Client, Serving, Any], Awaitable[None]],
    **options: Any,
) -> None:
    async def main() -> None:
        async with serve(checkpoint.directory, **options) as (client, serving, llm):
            await body(client, serving, llm)

    asyncio.run(main())


def _same_logprobs(got: list[dict[str, Any]], want: list[dict[str, Any]]) -> None:
    """The same tokens with the same logprobs, give or take the last float bits.

    Two requests: the second attaches the first's prompt from the prefix cache, which may move the
    last float bits, never the tokens.
    """
    assert [item["token"] for item in got] == [item["token"] for item in want]
    for a, b in zip(got, want, strict=True):
        assert a["logprob"] == pytest.approx(b["logprob"], abs=1e-5)


class TestTokenize:
    def test_a_prompt_round_trips_through_detokenize(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, serving: Serving, _: Any) -> None:
            response = await client.post(
                "/tokenize", json={"prompt": "hello there", "add_special_tokens": False}
            )
            assert response.status == 200
            answer = await response.json()
            assert answer["count"] == len(answer["tokens"])
            assert answer["max_model_len"] == serving.max_model_len
            assert "token_strs" not in answer

            back = await client.post("/detokenize", json={"tokens": answer["tokens"]})
            assert back.status == 200
            assert await back.json() == {"prompt": "hello there"}

        _run(checkpoint, body)

    def test_special_tokens_are_added_by_default(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            bare = await (
                await client.post("/tokenize", json={"prompt": "hi", "add_special_tokens": False})
            ).json()
            full = await (await client.post("/tokenize", json={"prompt": "hi"})).json()
            assert full["count"] > bare["count"]
            assert full["tokens"][-bare["count"] :] == bare["tokens"]

        _run(checkpoint, body)

    def test_token_strings_come_with_the_ids(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            answer = await (
                await client.post(
                    "/tokenize",
                    json={"prompt": "ab", "add_special_tokens": False, "return_token_strs": True},
                )
            ).json()
            assert len(answer["token_strs"]) == answer["count"]
            assert "".join(answer["token_strs"]) == "ab"

        _run(checkpoint, body)

    def test_a_conversation_counts_as_its_generation_prompt(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            chat = await (await client.post("/tokenize", json={"messages": _USER})).json()
            counted = await (
                await client.post(
                    "/v1/messages/count_tokens", json={"messages": _USER, "model": "tiny"}
                )
            ).json()
            assert chat["count"] == counted["input_tokens"]

        _run(checkpoint, body)

    @pytest.mark.parametrize(
        "payload",
        [{}, {"prompt": "a", "messages": _USER}],
        ids=["neither", "both"],
    )
    def test_prompt_and_messages_are_one_or_the_other(
        self, checkpoint: TinyCheckpoint, payload: dict[str, object]
    ) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            response = await client.post("/tokenize", json=payload)
            assert response.status == 400
            error = (await response.json())["error"]
            assert "prompt or messages" in error["message"]

        _run(checkpoint, body)

    def test_another_model_name_is_404(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            response = await client.post("/tokenize", json={"prompt": "a", "model": "other"})
            assert response.status == 404

        _run(checkpoint, body)

    def test_empty_and_overlong_prompts_are_tokenized(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, serving: Serving, _: Any) -> None:
            empty = await client.post("/tokenize", json={"prompt": "", "add_special_tokens": False})
            assert empty.status == 200
            assert (await empty.json())["count"] == 0

            overlong = await client.post(
                "/tokenize",
                json={"prompt": "a" * (serving.max_model_len + 10), "add_special_tokens": False},
            )
            assert overlong.status == 200
            data = await overlong.json()
            assert data["count"] > serving.max_model_len

        _run(checkpoint, body)


class TestDetokenize:
    @pytest.mark.parametrize("tokens", [[-1], ["a"], [True]], ids=["negative", "text", "bool"])
    def test_ids_must_be_non_negative_integers(
        self, checkpoint: TinyCheckpoint, tokens: list[object]
    ) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            response = await client.post("/detokenize", json={"tokens": tokens})
            assert response.status == 400
            assert (await response.json())["error"]["param"] == "tokens"

        _run(checkpoint, body)

    def test_an_id_outside_the_vocabulary_is_refused(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, serving: Serving, _: Any) -> None:
            assert serving.tokenizer is not None
            vocab = serving.tokenizer.model_vocab_size
            response = await client.post("/detokenize", json={"tokens": [vocab]})
            assert response.status == 400
            assert "vocabulary" in (await response.json())["error"]["message"]

        _run(checkpoint, body)

    def test_tokens_are_required(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            response = await client.post("/detokenize", json={})
            assert response.status == 400

        _run(checkpoint, body)


class TestPriority:
    @pytest.mark.parametrize(
        ("path", "payload"),
        [
            ("/v1/chat/completions", {"messages": _USER}),
            ("/v1/completions", {"prompt": "hello"}),
            ("/v1/responses", {"input": "hello"}),
            ("/v1/messages", {"messages": _USER, "max_tokens": 4}),
            ("/generate", {"prompt": "hello"}),
        ],
    )
    def test_the_priority_and_the_time_limits_reach_the_engine(
        self, checkpoint: TinyCheckpoint, path: str, payload: dict[str, object]
    ) -> None:
        async def body(client: Client, _: Serving, llm: Any) -> None:
            extra = {"priority": 7, "ttft_slo_ms": 1500, "timeout_s": 60.5}
            response = await client.post(path, json={**payload, **extra})
            assert response.status == 200, await response.text()
            [request] = llm.requests
            assert (request.priority, request.ttft_slo_ms, request.timeout_s) == (7, 1500.0, 60.5)

        _run(checkpoint, body, scripts=[script("ok")])


class TestResponsesSampling:
    def test_logprobs_come_with_the_text_and_match_chat(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            common = {"temperature": 0, "top_k": 1}
            answer = await (
                await client.post(
                    "/v1/responses",
                    json={"input": "hello", "max_output_tokens": 4, "top_logprobs": 2, **common},
                )
            ).json()
            part = answer["output"][0]["content"][0]
            assert len(part["logprobs"]) == answer["usage"]["output_tokens"]
            assert all(len(item["top_logprobs"]) == 2 for item in part["logprobs"])

            chat = await (
                await client.post(
                    "/v1/chat/completions",
                    json={
                        "messages": _USER,
                        "max_tokens": 4,
                        "logprobs": True,
                        "top_logprobs": 2,
                        **common,
                    },
                )
            ).json()
            _same_logprobs(part["logprobs"], chat["choices"][0]["logprobs"]["content"])

        _run(checkpoint, body)

    def test_streamed_logprobs_equal_the_whole_answer(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            request = {
                "input": "hello",
                "max_output_tokens": 4,
                "temperature": 0,
                "top_logprobs": 1,
            }
            whole = await (await client.post("/v1/responses", json=request)).json()
            frames = await read_sse(
                await client.post("/v1/responses", json={**request, "stream": True})
            )
            streamed = [
                item
                for event, data in frames
                if event == "response.output_text.delta"
                for item in data["logprobs"]
            ]
            done = next(data for event, data in frames if event == "response.output_text.done")
            assert streamed == done["logprobs"]
            _same_logprobs(streamed, whole["output"][0]["content"][0]["logprobs"])

        _run(checkpoint, body)


class TestPromptLogprobs:
    @pytest.mark.parametrize(
        ("path", "payload"),
        [
            ("/v1/completions", {"prompt": "hello there", "max_tokens": 2, "temperature": 0.0}),
            ("/v1/chat/completions", {"messages": _USER, "max_tokens": 2, "temperature": 0.0}),
        ],
    )
    def test_every_prompt_token_has_an_item(
        self, checkpoint: TinyCheckpoint, path: str, payload: dict[str, object]
    ) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            response = await client.post(path, json={**payload, "prompt_logprobs": 2})
            assert response.status == 200, await response.text()
            answer = await response.json()
            items = answer["prompt_logprobs"]
            assert len(items) == answer["usage"]["prompt_tokens"]
            assert items[0] is None
            for item in items[1:]:
                assert 1 <= len(item) <= 3  # the prompt token and up to two alternatives
                for entry in item.values():
                    assert set(entry) == {"logprob", "rank", "decoded_token"}
                    assert entry["logprob"] <= 0

        _run(checkpoint, body)

    def test_without_the_field_the_answer_has_none(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            answer = await (
                await client.post("/v1/completions", json={"prompt": "hi", "max_tokens": 1})
            ).json()
            assert "prompt_logprobs" not in answer

        _run(checkpoint, body)

    def test_a_stream_is_refused(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving, __: Any) -> None:
            response = await client.post(
                "/v1/completions",
                json={"prompt": "hi", "max_tokens": 1, "stream": True, "prompt_logprobs": 1},
            )
            assert response.status == 400
            assert (await response.json())["error"]["param"] == "prompt_logprobs"

        _run(checkpoint, body)
