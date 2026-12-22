"""The reasoning token budget over HTTP on the tiny GPT-2, in all three protocols.

The byte tokenizer spells ``</think>`` with eight tokens, the hard case: there is no single id a
grammar could wait for. The tiny model never closes a block by itself, so a closed block and a
valid answer after it show that the budget wrote the marker and handed over to the grammar.
"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import pytest

pytest.importorskip("torch")
pytest.importorskip("aiohttp")
pytest.importorskip("llguidance")

from ayaka.configs.server import ServerConfig
from ayaka.entrypoints.parsers.output import OutputFormat
from gpt2_support import hf_state, tiny_config, write_checkpoint
from serving_support import parse_sse, serve
from tokenizer_fakes import ToolTokenizer, loaded_for

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from aiohttp.test_utils import TestClient

pytestmark = pytest.mark.unit

_BUDGET = 6
_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "maxLength": 5}},
    "required": ["answer"],
    "additionalProperties": False,
}
_PARAMETERS = {
    "type": "object",
    "properties": {"city": {"type": "string", "maxLength": 5}},
    "required": ["city"],
    "additionalProperties": False,
}


class _ThinkTokenizer(ToolTokenizer):
    """A chat template that opens the reasoning block, as DeepSeek-R1's does."""

    def apply_chat_template(self, *args: Any, **kwargs: Any) -> str:
        return super().apply_chat_template(*args, **kwargs) + "<think>\n"


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # The model has exactly the tokenizer's ids: the text inside the block is sampled freely.
    config = tiny_config(vocab_size=ToolTokenizer().vocab_size, max_position_embeddings=1024)
    directory = tmp_path_factory.mktemp("budget-gpt2")
    write_checkpoint(directory, hf_state(config), config)
    return directory


def _run(checkpoint: Path, body: Callable[[TestClient[Any, Any], Any], Awaitable[None]]) -> None:
    async def main() -> None:
        tokenizer = _ThinkTokenizer()
        async with serve(
            checkpoint,
            config=ServerConfig(reasoning_effort_budgets=(("low", _BUDGET),)),
            tokenizer=loaded_for(tokenizer, stream=False),
            output_format=OutputFormat.resolve(
                reasoning="deepseek_r1", tool_calls="hermes", tokenizer=tokenizer
            ),
            max_tokens_per_step=64,
            num_blocks=600,
        ) as (client, _, llm):
            await body(client, llm)

    asyncio.run(main())


def _valid(text: str) -> None:
    value = json.loads(text)
    assert set(value) == {"answer"}
    assert len(value["answer"]) <= 5


def _chat(**extra: Any) -> dict[str, Any]:
    return {
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "low",
        "temperature": 1.0,
        "seed": 5,
        "max_tokens": 80,
        **extra,
    }


_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "a", "schema": _SCHEMA, "strict": True},
}


class TestChat:
    @pytest.mark.parametrize("seed", range(3))
    def test_the_forced_marker_hands_over_to_the_schema(self, checkpoint: Path, seed: int) -> None:
        async def body(client: TestClient[Any, Any], llm: Any) -> None:
            request = _chat(response_format=_FORMAT, seed=seed)
            answer = await (await client.post("/v1/chat/completions", json=request)).json()

            choice = answer["choices"][0]
            assert 0 < len(choice["message"]["reasoning_content"]) <= _BUDGET
            _valid(choice["message"]["content"])
            assert choice["finish_reason"] == "stop"

        _run(checkpoint, body)

    def test_streaming_gives_the_same_split(self, checkpoint: Path) -> None:
        async def body(client: TestClient[Any, Any], llm: Any) -> None:
            request = _chat(response_format=_FORMAT, stream=True)
            response = await client.post("/v1/chat/completions", json=request)
            chunks = [
                json.loads(data) for _, data in parse_sse(await response.text()) if data[0] == "{"
            ]

            deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
            reasoning = "".join(d.get("reasoning_content") or "" for d in deltas)
            assert 0 < len(reasoning) <= _BUDGET
            _valid("".join(d.get("content") or "" for d in deltas))

        _run(checkpoint, body)

    def test_the_forced_marker_hands_over_to_a_required_tool_call(self, checkpoint: Path) -> None:
        async def body(client: TestClient[Any, Any], llm: Any) -> None:
            tool = {"name": "get_weather", "parameters": _PARAMETERS, "strict": True}
            request = _chat(
                tools=[{"type": "function", "function": tool}],
                tool_choice="required",
                parallel_tool_calls=False,
                max_tokens=120,
            )
            answer = await (await client.post("/v1/chat/completions", json=request)).json()

            choice = answer["choices"][0]
            assert choice["finish_reason"] == "tool_calls"
            [call] = choice["message"]["tool_calls"]
            assert set(json.loads(call["function"]["arguments"])) == {"city"}

        _run(checkpoint, body)

    def test_every_sibling_of_a_request_has_its_own_budget(self, checkpoint: Path) -> None:
        async def body(client: TestClient[Any, Any], llm: Any) -> None:
            request = _chat(response_format=_FORMAT, n=3)
            answer = await (await client.post("/v1/chat/completions", json=request)).json()

            assert len(answer["choices"]) == 3
            for choice in answer["choices"]:
                assert 0 < len(choice["message"]["reasoning_content"]) <= _BUDGET
                _valid(choice["message"]["content"])
            assert len({c["message"]["reasoning_content"] for c in answer["choices"]}) > 1

        _run(checkpoint, body)


@pytest.mark.parametrize("stream", [False, True])
def test_responses(checkpoint: Path, stream: bool) -> None:
    async def body(client: TestClient[Any, Any], llm: Any) -> None:
        request = {
            "input": "hi",
            "reasoning": {"effort": "low"},
            "temperature": 0.0,
            "max_output_tokens": 80,
            "stream": stream,
            "text": {
                "format": {"type": "json_schema", "name": "a", "schema": _SCHEMA, "strict": True}
            },
        }
        response = await client.post("/v1/responses", json=request)
        if stream:
            frames = [json.loads(d) for _, d in parse_sse(await response.text()) if d[0] == "{"]
            [answer] = [f["response"] for f in frames if f["type"] == "response.completed"]
        else:
            answer = await response.json()

        [message] = [item for item in answer["output"] if item["type"] == "message"]
        _valid(message["content"][0]["text"])
        assert any(item["type"] == "reasoning" for item in answer["output"])

    _run(checkpoint, body)


@pytest.mark.parametrize("stream", [False, True])
def test_messages(checkpoint: Path, stream: bool) -> None:
    # Anthropic's smallest budget is 1024 tokens, the whole context of the tiny model, so the
    # request is checked for its budget here and the hand-over by the two protocols above.
    async def body(client: TestClient[Any, Any], llm: Any) -> None:
        seen: list[Any] = []
        add = llm.add

        async def spy(request: Any) -> Any:
            seen.append(request)
            return await add(request)

        llm.add = spy
        request = {
            "model": "tiny",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "max_tokens": 1100,
            "stop_sequences": ["e"],
            "stream": stream,
        }
        response = await client.post("/v1/messages", json=request)
        text = await response.text()

        assert response.status == 200, text
        assert seen[0].reasoning_budget.max_reasoning_tokens == 1024
        assert "thinking" in text

    _run(checkpoint, body)
