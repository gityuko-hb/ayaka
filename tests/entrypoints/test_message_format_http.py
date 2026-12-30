"""A model that writes its turns as marked messages (Inkling 2), over HTTP in every protocol."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import pytest

pytest.importorskip("torch")
pytest.importorskip("aiohttp")

from ayaka.configs.server import ServerConfig
from ayaka.entrypoints.parsers.output import OutputFormat
from gpt2_support import hf_state, tiny_config, write_checkpoint
from inkling_tokenizer import MARKERS, InklingTokenizer
from serving_support import read_sse, script, serve
from tokenizer_fakes import loaded_for

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from aiohttp.test_utils import TestClient

pytestmark = pytest.mark.unit

_PARAMETERS = {
    "type": "object",
    "properties": {"city": {"type": "string", "maxLength": 5}},
    "required": ["city"],
    "additionalProperties": False,
}
_CHAT_TOOL = {
    "type": "function",
    "function": {"name": "weather", "parameters": _PARAMETERS, "strict": True},
}
_CALL = '{"name":"weather","args":{"city":"Hue"}}'


def _turn(*parts: str) -> list[Any]:
    """A scripted turn: marker tokens with their ids, everything else as bytes."""
    return script(*((MARKERS[part], part) if part in MARKERS else part for part in parts))


_TURN = (
    "<|message_model|>",
    "<|content_thinking|>",
    "Check it.",
    "<|end_message|>",
    "<|message_model|>",
    "<|content_text|>",
    "One moment.",
    "<|end_message|>",
    "<|message_model|>",
    "weather",
    "<|content_invoke_tool_json|>",
    _CALL,
    "<|end_message|>",
    "<|content_model_end_sampling|>",
)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    config = tiny_config(vocab_size=InklingTokenizer().vocab_size, max_position_embeddings=1024)
    directory = tmp_path_factory.mktemp("messages-gpt2")
    write_checkpoint(directory, hf_state(config), config)
    return directory


def _run(
    checkpoint: Path,
    body: Callable[[TestClient[Any, Any], Any], Awaitable[None]],
    scripts: list[list[Any]] | None = None,
) -> None:
    async def main() -> None:
        tokenizer = InklingTokenizer()
        async with serve(
            checkpoint,
            config=ServerConfig(reasoning_effort_budgets=(("low", 6),)),
            tokenizer=loaded_for(tokenizer, stream=False),
            output_format=OutputFormat.resolve(
                reasoning="inkling", tool_calls="inkling", tokenizer=tokenizer
            ),
            scripts=scripts,
            max_tokens_per_step=64,
            num_blocks=600,
        ) as (client, _, llm):
            await body(client, llm)

    asyncio.run(main())


async def _post(client: TestClient[Any, Any], path: str, body: dict[str, Any]) -> Any:
    response = await client.post(path, json=body)
    assert response.status == 200, await response.text()
    return await response.json()


def _chat(**extra: Any) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 80, **extra}


class TestScripted:
    def test_chat_completions(self, checkpoint: Path) -> None:
        async def body(client: TestClient[Any, Any], llm: Any) -> None:
            answer = await _post(client, "/v1/chat/completions", _chat(tools=[_CHAT_TOOL]))
            message = answer["choices"][0]["message"]

            assert message["content"] == "One moment."
            assert message["reasoning_content"] == "Check it."
            [call] = message["tool_calls"]
            assert call["function"]["name"] == "weather"
            assert json.loads(call["function"]["arguments"]) == {"city": "Hue"}
            assert answer["choices"][0]["finish_reason"] == "tool_calls"
            assert not llm.requests[0].sampling.skip_special_tokens
            details = answer["usage"]["completion_tokens_details"]
            assert details["reasoning_tokens"] == len("Check it.")

        _run(checkpoint, body, [_turn(*_TURN)])

    def test_a_stream_never_shows_a_marker(self, checkpoint: Path) -> None:
        async def body(client: TestClient[Any, Any], _llm: Any) -> None:
            response = await client.post(
                "/v1/chat/completions", json=_chat(tools=[_CHAT_TOOL], stream=True)
            )
            frames = [data for _, data in await read_sse(response) if isinstance(data, dict)]
            deltas = [choice["delta"] for frame in frames for choice in frame["choices"]]

            assert "".join(d.get("content") or "" for d in deltas) == "One moment."
            assert "".join(d.get("reasoning_content") or "" for d in deltas) == "Check it."
            assert "<|" not in json.dumps(deltas)

        _run(checkpoint, body, [_turn(*_TURN)])

    def test_messages_and_responses(self, checkpoint: Path) -> None:
        async def body(client: TestClient[Any, Any], _llm: Any) -> None:
            tool = {"name": "weather", "input_schema": _PARAMETERS}
            request = {**_chat(tools=[tool], thinking={"type": "adaptive"}), "model": "tiny"}
            blocks = (await _post(client, "/v1/messages", request))["content"]
            assert [block["type"] for block in blocks] == ["thinking", "text", "tool_use"]
            assert blocks[2]["input"] == {"city": "Hue"}

            tool = {"type": "function", "name": "weather", "parameters": _PARAMETERS}
            answer = await _post(client, "/v1/responses", {"input": "hi", "tools": [tool]})
            kinds = [item["type"] for item in answer["output"]]
            assert kinds == ["reasoning", "message", "function_call"]

        _run(checkpoint, body, [_turn(*_TURN), _turn(*_TURN)])

    def test_effort_none_still_reads_the_messages(self, checkpoint: Path) -> None:
        async def body(client: TestClient[Any, Any], llm: Any) -> None:
            answer = await _post(client, "/v1/chat/completions", _chat(reasoning_effort="none"))
            assert answer["choices"][0]["message"]["content"] == "One moment."
            prompt = InklingTokenizer().decode(llm.requests[0].prompt)
            assert "Effort: none" in prompt
            assert prompt.endswith("<|end_message|>")

        _run(checkpoint, body, [_turn(*_TURN[4:8], _TURN[-1])])

    def test_the_budget_opens_with_the_header_of_the_message(self, checkpoint: Path) -> None:
        async def body(client: TestClient[Any, Any], llm: Any) -> None:
            await _post(client, "/v1/chat/completions", _chat(reasoning_effort="low"))
            budget = llm.requests[0].reasoning_budget
            assert budget.max_reasoning_tokens == 6
            assert budget.open_token_ids == tuple(MARKERS[text] for text in _TURN[:2])
            assert budget.close_token_ids == (MARKERS["<|end_message|>"],)

        _run(checkpoint, body, [_turn(*_TURN[:8], _TURN[-1])])

    def test_plain_completions_keep_the_default_text(self, checkpoint: Path) -> None:
        async def body(client: TestClient[Any, Any], llm: Any) -> None:
            await _post(client, "/v1/completions", {"prompt": "hi", "max_tokens": 2})
            assert llm.requests[0].sampling.skip_special_tokens

        _run(checkpoint, body, [script("ok")])


class TestRealEngine:
    """The tiny GPT-2 knows nothing of the format; the grammar makes it write it."""

    @pytest.mark.parametrize("seed", range(3))
    def test_a_named_tool_is_called(self, checkpoint: Path, seed: int) -> None:
        pytest.importorskip("llguidance")

        async def body(client: TestClient[Any, Any], _llm: Any) -> None:
            choice = {"type": "function", "function": {"name": "weather"}}
            request = _chat(tools=[_CHAT_TOOL], tool_choice=choice, seed=seed)
            answer = await _post(client, "/v1/chat/completions", request)
            [call] = answer["choices"][0]["message"]["tool_calls"]
            assert call["function"]["name"] == "weather"
            assert set(json.loads(call["function"]["arguments"])) == {"city"}

        _run(checkpoint, body)

    def test_a_json_answer_starts_after_its_marker(self, checkpoint: Path) -> None:
        pytest.importorskip("llguidance")

        async def body(client: TestClient[Any, Any], _llm: Any) -> None:
            schema = {"name": "a", "schema": _PARAMETERS, "strict": True}
            request = _chat(
                response_format={"type": "json_schema", "json_schema": schema},
                logit_bias={str(MARKERS["<|content_text|>"]): 100},
                seed=1,
            )
            answer = await _post(client, "/v1/chat/completions", request)
            assert set(json.loads(answer["choices"][0]["message"]["content"])) == {"city"}

        _run(checkpoint, body)
