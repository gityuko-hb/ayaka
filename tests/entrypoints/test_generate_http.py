"""``POST /generate`` on the tiny GPT-2: token ids in, text and token ids out."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest

pytest.importorskip("torch")
pytest.importorskip("aiohttp")

from gpt2_support import hf_state, tiny_config, write_checkpoint
from serving_support import read_sse, serve
from tiny_model import TinyCheckpoint, write_tiny_gpt2

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from aiohttp.test_utils import TestClient

    from ayaka.entrypoints.server.serving import Serving

pytestmark = pytest.mark.unit

type Client = TestClient[Any, Any]
_GREEDY = {"temperature": 0, "max_tokens": 5, "ignore_eos": True}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> TinyCheckpoint:
    return write_tiny_gpt2(tmp_path_factory.mktemp("tiny-gpt2"))


def _run(checkpoint: TinyCheckpoint, body: Callable[[Client, Serving], Awaitable[None]]) -> None:
    async def main() -> None:
        async with serve(checkpoint.directory) as (client, serving, _):
            await body(client, serving)

    asyncio.run(main())


async def _post(client: Client, payload: dict[str, object]) -> dict[str, Any]:
    response = await client.post("/generate", json=payload)
    assert response.status == 200, await response.text()
    return await response.json()


class TestGenerate:
    def test_the_answer_has_the_token_ids_and_their_text(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, serving: Serving) -> None:
            prompt = (await (await client.post("/tokenize", json={"prompt": "hello"})).json())[
                "tokens"
            ]
            answer = await _post(client, {"prompt_token_ids": prompt, **_GREEDY})

            assert answer["prompt_token_ids"] == prompt
            [output] = answer["outputs"]
            assert len(output["token_ids"]) == 5 == answer["usage"]["completion_tokens"]
            assert output["finish_reason"] == "length"
            text, _ = await serving.detokenize(tuple(output["token_ids"]))
            assert output["text"] == text

        _run(checkpoint, body)

    def test_text_and_token_prompts_give_the_completions_answer(
        self, checkpoint: TinyCheckpoint
    ) -> None:
        async def body(client: Client, _: Serving) -> None:
            by_text = await _post(client, {"prompt": "hello", **_GREEDY})
            by_ids = await _post(
                client, {"prompt_token_ids": by_text["prompt_token_ids"], **_GREEDY}
            )
            completion = await (
                await client.post("/v1/completions", json={"prompt": "hello", **_GREEDY})
            ).json()

            assert by_ids["outputs"][0]["token_ids"] == by_text["outputs"][0]["token_ids"]
            assert by_text["outputs"][0]["text"] == completion["choices"][0]["text"]

        _run(checkpoint, body)

    def test_a_stream_says_what_the_whole_answer_says(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving) -> None:
            request = {"prompt": "hello", "logprobs": 1, "prompt_logprobs": 1, **_GREEDY}
            whole = await _post(client, request)
            frames = await read_sse(
                await client.post("/generate", json={**request, "stream": True})
            )

            assert frames[-1][1] == "[DONE]"
            data = [frame for _, frame in frames if isinstance(frame, dict)]
            outputs = [output for frame in data for output in frame.get("outputs", [])]
            ids = [token for output in outputs for token in output["token_ids"]]
            text = "".join(output["text"] for output in outputs)
            logprobs = [entry for output in outputs for entry in output.get("logprobs", [])]
            [prompt] = [frame["prompt_logprobs"] for frame in data if "prompt_logprobs" in frame]
            [expected] = whole["outputs"]
            assert ids == expected["token_ids"]
            assert text == expected["text"]
            assert [e["token_id"] for e in logprobs] == [
                e["token_id"] for e in expected["logprobs"]
            ]
            assert [e["token_id"] for e in prompt] == [
                e["token_id"] for e in whole["prompt_logprobs"]
            ]
            assert data[-1]["outputs"][0]["finish_reason"] == "length"
            assert data[-1]["usage"]["completion_tokens"] == 5

        _run(checkpoint, body)

    def test_several_sequences_have_one_output_each(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving) -> None:
            answer = await _post(
                client,
                {"prompt": "hello", "n": 3, "temperature": 1.0, "seed": 7, "max_tokens": 4},
            )

            assert [output["index"] for output in answer["outputs"]] == [0, 1, 2]
            assert all(1 <= len(output["token_ids"]) <= 4 for output in answer["outputs"])

        _run(checkpoint, body)

    def test_logprobs_are_by_token_id(self, checkpoint: TinyCheckpoint) -> None:
        async def body(client: Client, _: Serving) -> None:
            answer = await _post(client, {"prompt": "hello", "logprobs": 2, **_GREEDY})

            [output] = answer["outputs"]
            assert [e["token_id"] for e in output["logprobs"]] == output["token_ids"]
            assert all(len(e["top_logprobs"]) == 2 for e in output["logprobs"])
            assert "prompt_logprobs" not in answer

        _run(checkpoint, body)

    @pytest.mark.parametrize(
        "payload",
        [{}, {"prompt": "a", "prompt_token_ids": [1]}, {"prompt_token_ids": []}],
        ids=["neither", "both", "empty"],
    )
    def test_a_bad_prompt_is_refused(
        self, checkpoint: TinyCheckpoint, payload: dict[str, object]
    ) -> None:
        async def body(client: Client, _: Serving) -> None:
            response = await client.post("/generate", json=payload)
            assert response.status == 400
            assert (await response.json())["error"]["param"] == "prompt_token_ids"

        _run(checkpoint, body)


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/generate", {"prompt": "hi"}),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/responses", {"input": "hi"}),
    ],
)
def test_an_answer_without_a_limit_fills_the_context(
    tmp_path: Path, path: str, body: dict[str, Any]
) -> None:
    # It used to stop after the 128 tokens SamplingParams defaults to; Codex sends no limit.
    config = tiny_config(vocab_size=260, max_position_embeddings=256)  # the tokenizer's ids
    write_checkpoint(tmp_path, hf_state(config), config)

    async def main() -> None:
        async with serve(tmp_path, max_tokens_per_step=64, num_blocks=80) as (client, _, _):
            response = await client.post(path, json={**body, "temperature": 0, "ignore_eos": True})
            usage = (await response.json())["usage"]

        prompt = usage.get("prompt_tokens") or usage["input_tokens"]
        answer = usage.get("completion_tokens") or usage["output_tokens"]
        assert prompt + answer == 256

    asyncio.run(main())
