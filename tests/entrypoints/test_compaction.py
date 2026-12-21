"""Unit, watermark, HTTP, and 1,000-seed fuzz tests for turn-safe context compaction."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import itertools
import random
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.configs.server import ServerConfig
from ayaka.configs.tokenizer import TokenizerConfig
from ayaka.core.errors import ContextLengthError
from ayaka.core.multimodal import VisionSpec
from ayaka.entrypoints.conversation import Conversation, ToolCall, ToolSpec, Turn
from ayaka.entrypoints.parsers.output import OutputFormat
from ayaka.entrypoints.render.selection import PromptRenderer, RenderRequest
from ayaka.entrypoints.server._truncation import render_truncated_chat
from ayaka.entrypoints.server.compaction import (
    CompactionConfig,
    ProtocolKind,
    compact_conversation,
    group_exchanges,
    verify_protocol_invariants,
)
from ayaka.multimodal.png import make_ide_screenshot_png
from ayaka.multimodal.preprocess import image_token_count
from ayaka.tokenizers.contracts import EncodeOptions
from ayaka.tokenizers.service import TokenizerService
from tokenizer_fakes import BOS, MODEL_VOCAB, SPECIALS, FakeTokenizer, loaded_for

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping, Sequence
    from pathlib import Path

    from ayaka.tokenizers.ports import DecodeStreamLike

pytestmark = pytest.mark.unit


def _cost_measure(cost_by_turn: dict[int, int], *, base_cost: int = 0) -> tuple[list[int], Any]:
    """Build a deterministic token-counting callback that tracks call count."""
    calls = [0]

    def measure(conv: Conversation) -> tuple[bool, int]:
        calls[0] += 1
        total = base_cost + sum(cost_by_turn.get(id(t), 1) for t in conv.turns)
        return True, total

    return calls, measure


def _to_anthropic_wire_messages(conversation: Conversation) -> list[dict[str, object]]:
    """Serialize ``conversation`` into Anthropic ``messages`` payloads to check wire validity."""
    messages: list[dict[str, object]] = []
    for turn in conversation.turns:
        if turn.role == "user":
            block: dict[str, object] = {"type": "text", "text": turn.text}
            if messages and messages[-1]["role"] == "user":
                content = messages[-1]["content"]
                assert isinstance(content, list)
                content.append(block)
            else:
                messages.append({"role": "user", "content": [block]})
        elif turn.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": turn.tool_call_id or "",
                "content": turn.text,
            }
            if messages and messages[-1]["role"] == "user":
                content = messages[-1]["content"]
                assert isinstance(content, list)
                content.append(block)
            else:
                messages.append({"role": "user", "content": [block]})
        elif turn.role == "assistant":
            blocks: list[dict[str, object]] = []
            if turn.reasoning:
                blocks.append({"type": "thinking", "thinking": turn.reasoning})
            if turn.text:
                blocks.append({"type": "text", "text": turn.text})
            for call in turn.tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": dict(call.arguments),
                    }
                )
            messages.append({"role": "assistant", "content": blocks})
    return messages


def _random_conversation(rng: random.Random) -> tuple[Conversation, dict[int, int]]:
    """Generate a valid multi-turn coding-agent conversation with random tool chains."""
    tools = tuple(
        ToolSpec(
            name=f"tool_{i}",
            description=f"Tool {i}",
            parameters={"type": "object", "properties": {"arg": {"type": "string"}}},
        )
        for i in range(rng.randint(1, 3))
    )
    turns: list[Turn] = []
    costs: dict[int, int] = {}
    call_seq = 0
    num_exchanges = rng.randint(2, 10)

    for ex_idx in range(num_exchanges):
        u_turn = Turn(role="user", text=f"user-{ex_idx}-{rng.randint(0, 9999)}")
        turns.append(u_turn)
        costs[id(u_turn)] = rng.randint(4, 25)

        if ex_idx == num_exchanges - 1 and rng.random() < 0.7:
            # Leave the final turn as the pending user prompt.
            break

        # 0..3 hops of parallel tool calls before the assistant answers
        hops = rng.randint(0, 3)
        for hop in range(hops):
            n_calls = rng.randint(1, 5)
            calls: list[ToolCall] = []
            for _ in range(n_calls):
                call_seq += 1
                tool_name = rng.choice(tools).name
                calls.append(
                    ToolCall(
                        id=f"call_{call_seq}",
                        name=tool_name,
                        arguments={"arg": f"v{call_seq}"},
                    )
                )
            a_tool = Turn(
                role="assistant",
                text="" if rng.random() < 0.5 else f"calling-{ex_idx}-{hop}",
                tool_calls=tuple(calls),
                reasoning=f"think-{ex_idx}-{hop}" if rng.random() < 0.4 else None,
            )
            turns.append(a_tool)
            costs[id(a_tool)] = rng.randint(6, 30)

            # Emit tool results (potentially permuted across parallel calls)
            order = list(calls)
            rng.shuffle(order)
            for call in order:
                t_res = Turn(
                    role="tool",
                    text=f"res-{call.id}-{rng.randint(0, 999)}",
                    tool_call_id=call.id,
                    name=call.name,
                )
                turns.append(t_res)
                costs[id(t_res)] = rng.randint(4, 25)

        a_final = Turn(
            role="assistant",
            text=f"answer-{ex_idx}-{rng.randint(0, 9999)}",
            reasoning=f"reason-{ex_idx}" if rng.random() < 0.3 else None,
        )
        turns.append(a_final)
        costs[id(a_final)] = rng.randint(4, 25)

    return Conversation(system="sys-exact", turns=tuple(turns), tools=tools), costs


class TestCompactionConfig:
    def test_defaults_and_validation(self) -> None:
        cfg = CompactionConfig()
        assert cfg.high_watermark == 0.90
        assert cfg.target_watermark == 0.70
        assert cfg.preserve_recent_exchanges == 1

        with pytest.raises(ValueError, match="watermarks"):
            CompactionConfig(high_watermark=0.6, target_watermark=0.8)
        with pytest.raises(ValueError, match="watermarks"):
            CompactionConfig(high_watermark=1.2, target_watermark=0.7)
        with pytest.raises(ValueError, match="watermarks"):
            CompactionConfig(high_watermark=0.9, target_watermark=0.0)
        with pytest.raises(ValueError, match="preserve_recent_exchanges"):
            CompactionConfig(preserve_recent_exchanges=0)


class TestGroupingAndInvariants:
    def test_parallel_tool_calls_stay_atomic(self) -> None:
        turns = (
            Turn(role="user", text="inspect files"),
            Turn(
                role="assistant",
                text="",
                tool_calls=(
                    ToolCall("c1", "read", {"path": "a.py"}),
                    ToolCall("c2", "read", {"path": "b.py"}),
                    ToolCall("c3", "read", {"path": "c.py"}),
                ),
            ),
            Turn(role="tool", text="A", tool_call_id="c2", name="read"),
            Turn(role="tool", text="B", tool_call_id="c1", name="read"),
            Turn(role="tool", text="C", tool_call_id="c3", name="read"),
            Turn(role="assistant", text="summary"),
            Turn(role="user", text="next"),
        )
        units = group_exchanges(turns, require_user_start=False)
        assert [len(u.turns) for u in units] == [1, 4, 1, 1]
        assert units[1].call_ids == frozenset({"c1", "c2", "c3"})

        anthropic_exchanges = group_exchanges(turns, require_user_start=True)
        assert [len(e.turns) for e in anthropic_exchanges] == [6, 1]
        assert anthropic_exchanges[0].turns[0].role == "user"
        assert anthropic_exchanges[1].turns[0].role == "user"

    def test_verify_protocol_invariants_detects_violations(self) -> None:
        orphan_tool = Conversation(
            system=None,
            turns=(
                Turn(role="tool", text="orphan", tool_call_id="c1", name="read"),
                Turn(role="user", text="hi"),
            ),
        )
        assert verify_protocol_invariants(orphan_tool, protocol="openai")
        assert verify_protocol_invariants(orphan_tool, protocol="anthropic")

        missing_result = Conversation(
            system=None,
            turns=(
                Turn(role="user", text="hi"),
                Turn(role="assistant", text="", tool_calls=(ToolCall("c1", "read", {}),)),
                Turn(role="user", text="where is it"),
            ),
        )
        assert any("unmatched" in err for err in verify_protocol_invariants(missing_result))

        wrong_id = Conversation(
            system=None,
            turns=(
                Turn(role="user", text="hi"),
                Turn(role="assistant", text="", tool_calls=(ToolCall("c1", "read", {}),)),
                Turn(role="tool", text="res", tool_call_id="c999", name="read"),
            ),
        )
        assert any("c999" in err for err in verify_protocol_invariants(wrong_id))

        assistant_first = Conversation(
            system=None,
            turns=(Turn(role="assistant", text="hello"), Turn(role="user", text="hi")),
        )
        assert verify_protocol_invariants(assistant_first, protocol="openai") == []
        assert any(
            "start with 'user'" in err
            for err in verify_protocol_invariants(assistant_first, protocol="anthropic")
        )

        consecutive_assistants = Conversation(
            system=None,
            turns=(
                Turn(role="user", text="hi"),
                Turn(role="assistant", text="a1"),
                Turn(role="assistant", text="a2"),
            ),
        )
        assert any(
            "consecutive assistant" in err
            for err in verify_protocol_invariants(consecutive_assistants, protocol="anthropic")
        )

    def test_system_and_tools_preserved_and_oversize_raises(self) -> None:
        tools = (ToolSpec(name="ls", description="list", parameters={"type": "object"}),)
        t1 = Turn(role="user", text="one")
        conv = Conversation(system="pinned-system", turns=(t1,), tools=tools)
        _, measure = _cost_measure({id(t1): 20}, base_cost=90)

        # Even 1 exchange fits hard limit (110 <= 115), though > 90% watermark -> must NOT raise.
        kept, report = compact_conversation(conv, measure, max_prompt_tokens=115)
        assert kept == conv
        assert not report.compacted

        # Exceeding hard limit with only 1 exchange raises ContextLengthError.
        with pytest.raises(ContextLengthError):
            compact_conversation(conv, measure, max_prompt_tokens=100)


class TestWatermarkPrefixStability:
    def test_watermark_chunking_keeps_prefix_stable_between_70_and_90_percent(self) -> None:
        """After compacting to <=70%, subsequent turns up to 90% must not re-compact."""
        max_prompt = 100
        cfg = CompactionConfig(high_watermark=0.90, target_watermark=0.70)

        # Build a growing session where each user+assistant exchange costs 10 tokens.
        turns: list[Turn] = []
        costs: dict[int, int] = {}
        compaction_events = 0
        previous_first_turn: Turn | None = None
        stable_prefix_turns = 0

        for step in range(1, 20):
            u = Turn(role="user", text=f"u{step}")
            a = Turn(role="assistant", text=f"a{step}")
            turns.append(u)
            costs[id(u)] = 5
            conv = Conversation(system="sys", turns=tuple(turns))
            _, measure = _cost_measure(costs)
            compacted, report = compact_conversation(
                conv,
                measure,
                max_prompt_tokens=max_prompt,
                config=cfg,
                protocol="anthropic",
            )
            assert verify_protocol_invariants(compacted, protocol="anthropic") == []
            if report.compacted:
                compaction_events += 1
                assert report.before_tokens > 90
                assert report.after_tokens <= 70
                turns = list(compacted.turns)
            elif previous_first_turn is not None and compacted.turns[0] == previous_first_turn:
                stable_prefix_turns += 1
            previous_first_turn = compacted.turns[0]

            turns.append(a)
            costs[id(a)] = 5

        # Compaction should happen only occasionally (chunked), leaving long stretches of
        # identical prefix for KV cache reuse.
        assert compaction_events >= 2
        assert stable_prefix_turns >= 10

    def test_watermark_fallback_finds_minimal_hard_cut(self) -> None:
        """When target_watermark cannot be reached, fallback finds minimal cut for max_prompt."""
        turns = (
            Turn(role="user", text="u0"),
            Turn(role="user", text="u1"),
            Turn(role="user", text="u2"),
            Turn(role="user", text="u3"),
        )
        costs = {id(turns[0]): 30, id(turns[1]): 10, id(turns[2]): 10, id(turns[3]): 80}
        conv = Conversation(system=None, turns=turns)
        _, measure = _cost_measure(costs)
        cfg = CompactionConfig(
            high_watermark=0.90,
            target_watermark=0.70,
            preserve_recent_exchanges=1,
        )

        compacted, report = compact_conversation(
            conv, measure, max_prompt_tokens=100, config=cfg, protocol="openai"
        )
        assert report.dropped_exchanges == 1
        assert report.after_tokens == 100
        assert compacted.turns == turns[1:]

    def test_render_truncated_chat_avoids_double_render_on_fast_path(self) -> None:
        service = TokenizerService(
            TokenizerConfig("fake", mode="hf"),
            max_model_len=256,
            model_vocab_size=MODEL_VOCAB,
            loaded=loaded_for(FakeTokenizer()),
        )
        renderer = PromptRenderer(service)
        orig_render = renderer.render
        calls: list[bool] = []

        def spy_render(
            req: RenderRequest, *, max_tokens: int | None = None, vouch: bool = True
        ) -> Any:
            calls.append(vouch)
            return orig_render(req, max_tokens=max_tokens, vouch=vouch)

        renderer.render = spy_render  # type: ignore[method-assign]

        conv = Conversation(system="sys", turns=(Turn(role="user", text="short question"),))
        rendered = render_truncated_chat(
            renderer,
            RenderRequest(conversation=conv),
            max_prompt_tokens=200,
            vouch=True,
            config=CompactionConfig(),
        )
        assert calls == [True]
        assert rendered.conversation == conv
        assert service.take_vouched(rendered.token_ids, EncodeOptions(max_output_tokens=1)) == (
            rendered.token_ids
        )

        # When compaction occurs, probes use vouch=False and only the final render vouches.
        calls.clear()
        long_conv = Conversation(
            system="sys",
            turns=(
                Turn(role="user", text="old " + "x" * 180),
                Turn(role="assistant", text="reply " + "y" * 180),
                Turn(role="user", text="final"),
            ),
        )
        compacted_rendered = render_truncated_chat(
            renderer,
            RenderRequest(conversation=long_conv),
            max_prompt_tokens=200,
            vouch=True,
            config=CompactionConfig(),
        )
        assert compacted_rendered.conversation is not None
        assert len(compacted_rendered.conversation.turns) == 1
        assert calls[0] is True
        assert calls[-1] is True
        assert False in calls
        assert (
            service.take_vouched(compacted_rendered.token_ids, EncodeOptions(max_output_tokens=1))
            == compacted_rendered.token_ids
        )


class TestFuzzProtocolInvariants:
    @pytest.mark.parametrize("protocol", ["openai", "anthropic"])
    def test_1000_seeded_histories_preserve_all_invariants(self, protocol: ProtocolKind) -> None:
        cfg = CompactionConfig(high_watermark=0.90, target_watermark=0.70)
        compacted_count = 0

        for seed in range(1000):
            rng = random.Random(seed)  # noqa: S311  # deterministic fuzz corpus
            conv, costs = _random_conversation(rng)
            assert verify_protocol_invariants(conv, protocol=protocol) == []

            exchanges = group_exchanges(conv.turns, require_user_start=True)
            last_cost = sum(costs[id(t)] for t in exchanges[-1].turns)
            total_cost = sum(costs[id(t)] for t in conv.turns)
            # Pick a limit that fits the final exchange while frequently forcing compaction.
            limit = rng.randint(max(last_cost, 1), max(total_cost, last_cost) + 5)

            _, measure = _cost_measure(costs)
            result, report = compact_conversation(
                conv,
                measure,
                max_prompt_tokens=limit,
                config=cfg,
                protocol=protocol,
            )

            # Byte-exact preservation of system and tools.
            assert result.system == conv.system
            assert result.tools == conv.tools
            # Hard budget respected.
            assert sum(costs[id(t)] for t in result.turns) <= limit
            # Zero protocol invariant violations.
            assert verify_protocol_invariants(result, protocol=protocol) == []
            # Result is always a suffix of original turns.
            assert conv.turns[len(conv.turns) - len(result.turns) :] == result.turns
            if report.compacted:
                compacted_count += 1
                assert report.dropped_turns == len(conv.turns) - len(result.turns)

            # Verify wire serialization for both OpenAI template_data and Anthropic messages.
            template_data = result.template_data()
            assert template_data.messages[0]["role"] == "system"
            if protocol == "anthropic":
                wire = _to_anthropic_wire_messages(result)
                assert wire[0]["role"] == "user"
                for prev, curr in itertools.pairwise(wire):
                    assert prev["role"] != curr["role"]

        assert compacted_count > 500


class TestAnthropicHttpCompaction:
    def test_anthropic_messages_truncates_multi_tool_history_safely(self, tmp_path: Path) -> None:
        pytest.importorskip("torch")
        pytest.importorskip("aiohttp")
        from serving_support import script, serve, write_long_gpt2

        checkpoint_dir = write_long_gpt2(tmp_path / "long-gpt2", positions=512)
        read_tool = {
            "name": "read_file",
            "description": "read a file",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        }
        grep_tool = {
            "name": "grep_code",
            "description": "search code",
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
            },
        }
        payload = {
            "model": "tiny",
            "max_tokens": 16,
            "system": "be concise",
            "tools": [read_tool, grep_tool],
            "messages": [
                {"role": "user", "content": "old request " + "x" * 260},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call_old_1",
                            "name": "read_file",
                            "input": {"path": "a.py"},
                        },
                        {
                            "type": "tool_use",
                            "id": "call_old_2",
                            "name": "grep_code",
                            "input": {"query": "old_sym"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_old_1",
                            "content": "old_res_1 " + "y" * 260,
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_old_2",
                            "content": "old_res_2",
                        },
                        {"type": "text", "text": "summarize old"},
                    ],
                },
                {"role": "assistant", "content": "old summary"},
                {"role": "user", "content": "recent request"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call_keep_1",
                            "name": "read_file",
                            "input": {"path": "b.py"},
                        },
                        {
                            "type": "tool_use",
                            "id": "call_keep_2",
                            "name": "grep_code",
                            "input": {"query": "keep_sym"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_keep_1",
                            "content": "keep_res_1",
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_keep_2",
                            "content": "keep_res_2",
                        },
                    ],
                },
                {"role": "assistant", "content": "recent summary"},
                {"role": "user", "content": "latest question"},
            ],
        }

        async def main() -> None:
            # Verify the uncompacted payload genuinely exceeds max_model_len=512.
            async with serve(
                checkpoint_dir,
                output_format=OutputFormat.resolve(tool_calls="hermes"),
                scripts=[script("unused")],
                num_blocks=None,
                config=ServerConfig(overlong_policy="reject"),
            ) as (client, _, engine):
                rejected = await client.post("/v1/messages", json=payload)
                assert rejected.status == 400
                assert engine.requests == []

            cfg = ServerConfig(overlong_policy="truncate")
            async with serve(
                checkpoint_dir,
                output_format=OutputFormat.resolve(tool_calls="hermes"),
                scripts=[script("Short answer.")],
                num_blocks=None,
                config=cfg,
            ) as (client, _, engine):
                resp = await client.post("/v1/messages", json=payload)
                assert resp.status == 200, await resp.text()
                body = await resp.json()
                assert body["role"] == "assistant"
                assert body["content"][0]["text"] == "Short answer."
                assert len(engine.requests) == 1
                prompt_ids = engine.requests[0].prompt
                assert isinstance(prompt_ids, tuple)
                assert len(prompt_ids) < 512

                decoded = FakeTokenizer().decode(prompt_ids)
                assert "<|im_start|>tools\nread_file,grep_code<|im_end|>" in decoded
                assert "<|im_start|>system\nbe concise<|im_end|>" in decoded
                for dropped_text in (
                    "old request",
                    "old_res_1",
                    "old_res_2",
                    "summarize old",
                    "old summary",
                    "a.py",
                    "old_sym",
                ):
                    assert dropped_text not in decoded
                for kept_text in (
                    "recent request",
                    "b.py",
                    "keep_sym",
                    "keep_res_1",
                    "keep_res_2",
                    "recent summary",
                    "latest question",
                ):
                    assert kept_text in decoded
                assert (
                    "<|im_start|>system\nbe concise<|im_end|>\n<|im_start|>user\nrecent request"
                    in decoded
                )

        asyncio.run(main())

    @pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/messages", "/v1/responses"])
    def test_multimodal_compaction_drops_stale_images(self, tmp_path: Path, route: str) -> None:
        pytest.importorskip("torch")
        pytest.importorskip("aiohttp")
        from aiohttp.test_utils import TestClient, TestServer

        from ayaka.engine.build import build_engine
        from ayaka.entrypoints.server.http import create_app
        from ayaka.entrypoints.server.serving import Serving
        from fake_engine import FakeEngine, script
        from serving_support import write_long_gpt2
        from tiny_model import tiny_engine_config

        image_token = 260
        image_marker = "<image>"
        vision_table: tuple[bytes, ...] = (
            *(bytes([i]) for i in range(256)),
            *(s.encode() for s in SPECIALS),
            image_marker.encode(),
        )
        vision_spec = VisionSpec(
            family="qwen3_5",
            image_token_id=image_token,
            patch_size=16,
            spatial_merge_size=2,
            min_pixels=4096,
            max_pixels=65536,
        )

        class _VisionTokenizer(FakeTokenizer):
            @property
            def vocab_size(self) -> int:
                return 261

            @property
            def max_token_id(self) -> int:
                return 260

            @property
            def valid_token_ids(self) -> frozenset[int]:
                return frozenset(range(261))

            def apply_chat_template(
                self,
                messages: Sequence[Mapping[str, Any]],
                *,
                tools: Sequence[Mapping[str, Any]] | None = None,
                add_generation_prompt: bool = True,
                chat_template: str | None = None,
                **kwargs: Any,
            ) -> str:
                del tools, chat_template, kwargs
                parts: list[str] = []
                for message in messages:
                    content = message["content"]
                    if isinstance(content, list):
                        rendered = "".join(
                            image_marker
                            if part.get("type") == "image"
                            else str(part.get("text", ""))
                            for part in content
                        )
                    else:
                        rendered = str(content)
                    parts.append(f"<|im_start|>{message['role']}\n{rendered}<|im_end|>\n")
                if add_generation_prompt:
                    parts.append("<|im_start|>assistant\n")
                return "".join(parts)

            def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
                self.encode_calls += 1
                ids: list[int] = []
                i = 0
                while i < len(text):
                    if text.startswith(image_marker, i):
                        ids.append(image_token)
                        i += len(image_marker)
                    else:
                        ids.extend(text[i].encode())
                        i += 1
                return [BOS, *ids] if add_special_tokens else ids

            def decode(
                self,
                ids: Sequence[int] | int,
                *,
                skip_special_tokens: bool = False,
                spaces_between_special_tokens: bool = True,
            ) -> str:
                del spaces_between_special_tokens
                seq = [ids] if isinstance(ids, int) else list(ids)
                special = set(SPECIALS.values())
                return b"".join(
                    vision_table[i] for i in seq if not (skip_special_tokens and i in special)
                ).decode("utf-8", errors="replace")

            def new_decode_stream(
                self, *, skip_special_tokens: bool = False
            ) -> DecodeStreamLike | None:
                del skip_special_tokens
                return None

            def get_vocab(self) -> dict[str, int]:
                return {**{str(i): i for i in range(260)}, image_marker: image_token}

            def get_decoded_vocab(self) -> tuple[bytes, ...]:
                return vision_table

            def token_bytes_table(self) -> tuple[bytes, ...]:
                return vision_table

        checkpoint_dir = write_long_gpt2(tmp_path / "vision-compact-gpt2", positions=512)
        old_png = make_ide_screenshot_png(64, 64)
        new_png = make_ide_screenshot_png(32, 32)
        assert old_png != new_png
        old_b64 = base64.b64encode(old_png).decode("ascii")
        new_b64 = base64.b64encode(new_png).decode("ascii")
        expected_tokens, expected_grid = image_token_count(32, 32, vision_spec)

        if route == "/v1/chat/completions":
            payload: dict[str, Any] = {
                "model": "tiny",
                "max_tokens": 8,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{old_b64}"},
                            },
                            {"type": "text", "text": "old image " + "x" * 450},
                        ],
                    },
                    {"role": "assistant", "content": "noted"},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{new_b64}"},
                            },
                            {"type": "text", "text": "describe new"},
                        ],
                    },
                ],
            }
        elif route == "/v1/messages":
            payload = {
                "model": "tiny",
                "max_tokens": 8,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": old_b64,
                                },
                            },
                            {"type": "text", "text": "old image " + "x" * 450},
                        ],
                    },
                    {"role": "assistant", "content": "noted"},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": new_b64,
                                },
                            },
                            {"type": "text", "text": "describe new"},
                        ],
                    },
                ],
            }
        else:
            payload = {
                "model": "tiny",
                "max_output_tokens": 8,
                "truncation": "auto",
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_image",
                                "image_url": f"data:image/png;base64,{old_b64}",
                            },
                            {"type": "input_text", "text": "old image " + "x" * 450},
                        ],
                    },
                    {"role": "assistant", "content": "noted"},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_image",
                                "image_url": f"data:image/png;base64,{new_b64}",
                            },
                            {"type": "input_text", "text": "describe new"},
                        ],
                    },
                ],
            }

        @contextlib.asynccontextmanager
        async def serve_vision() -> AsyncGenerator[tuple[TestClient[Any, Any], FakeEngine]]:
            core = build_engine(
                tiny_engine_config(checkpoint_dir, num_blocks=600),
                tokenizer=loaded_for(_VisionTokenizer(), stream=False),
            )
            info = replace(core.info, vision=vision_spec)
            llm = FakeEngine(info, [script("ok")])
            serving = Serving(ServerConfig(overlong_policy="truncate"), model_name="tiny")
            serving.attach(llm, core.tokenizer)
            server = TestServer(create_app(serving), handler_cancellation=True)
            try:
                async with TestClient(server) as client:
                    yield client, llm
            finally:
                await llm.shutdown()
                core.shutdown()

        async def main() -> None:
            async with serve_vision() as (client, engine):
                resp = await client.post(route, json=payload)
                assert resp.status == 200, await resp.text()
                assert len(engine.requests) == 1
                req = engine.requests[0]
                assert [img.data for img in req.images] == [new_png]
                assert len(req.image_spans) == 1
                span = req.image_spans[0]
                assert span.image_index == 0
                assert span.token_count == expected_tokens
                assert span.grid_thw == expected_grid
                assert isinstance(req.prompt, tuple)
                assert req.prompt[span.token_offset : span.token_offset + span.token_count] == (
                    (image_token,) * expected_tokens
                )
                assert req.prompt.count(image_token) == expected_tokens

        asyncio.run(main())

    def test_transitive_interleaved_tool_calls_stay_in_one_atomic_unit(self) -> None:
        turns = (
            Turn(role="user", text="start"),
            Turn(role="assistant", text="", tool_calls=(ToolCall("c1", "f1", {}),)),
            Turn(role="user", text="u1"),
            Turn(role="assistant", text="", tool_calls=(ToolCall("c2", "f2", {}),)),
            Turn(role="tool", text="r1", tool_call_id="c1", name="f1"),
            Turn(role="user", text="u2"),
            Turn(role="tool", text="r2", tool_call_id="c2", name="f2"),
            Turn(role="user", text="final"),
        )
        units = group_exchanges(turns, require_user_start=False)
        # turns[1..6] must stay in ONE unit so c2's tool result is never orphaned
        tool_unit = [u for u in units if "c1" in u.call_ids]
        assert len(tool_unit) == 1
        assert tool_unit[0].call_ids == frozenset({"c1", "c2"})
        assert any(t.tool_call_id == "c2" for t in tool_unit[0].turns)

    def test_verify_invariants_handles_duplicate_call_ids_and_anthropic_user_text_before_tool(
        self,
    ) -> None:
        dup_conv = Conversation(
            system=None,
            turns=(
                Turn(role="user", text="go"),
                Turn(
                    role="assistant",
                    text="",
                    tool_calls=(ToolCall("dup", "f", {}), ToolCall("dup", "f", {})),
                ),
                Turn(role="tool", text="r1", tool_call_id="dup", name="f"),
                Turn(role="tool", text="r2", tool_call_id="dup", name="f"),
            ),
        )
        assert verify_protocol_invariants(dup_conv, protocol="openai") == []

        anthropic_interleaved = Conversation(
            system=None,
            turns=(
                Turn(role="user", text="go"),
                Turn(role="assistant", text="", tool_calls=(ToolCall("c1", "f", {}),)),
                Turn(role="user", text="Output:"),
                Turn(role="tool", text="ok", tool_call_id="c1", name="f"),
            ),
        )
        assert verify_protocol_invariants(anthropic_interleaved, protocol="anthropic") == []

    def test_openai_compaction_keeps_leading_user_turn_by_default(self) -> None:
        conv = Conversation(
            system="sys",
            turns=(
                Turn(role="user", text="u1 " + "x" * 100),
                Turn(role="assistant", text="a1 " + "y" * 100),
                Turn(role="user", text="u2"),
                Turn(role="assistant", text="a2"),
                Turn(role="user", text="u3"),
            ),
        )

        def measure(c: Conversation) -> tuple[bool, int]:
            tokens = sum(len(t.text) for t in c.turns)
            return tokens <= 20, tokens

        compacted, report = compact_conversation(conv, measure, max_prompt_tokens=20)
        assert report.compacted
        assert compacted.turns[0].role == "user"

    def test_stateful_responses_persists_compacted_conversation_in_session_store(
        self, tmp_path: Path
    ) -> None:
        pytest.importorskip("torch")
        pytest.importorskip("aiohttp")
        from serving_support import script, serve, write_long_gpt2

        checkpoint_dir = write_long_gpt2(tmp_path / "long-gpt2-stateful")

        async def main() -> None:
            cfg = ServerConfig(overlong_policy="truncate")
            async with serve(
                checkpoint_dir,
                scripts=[script("a1"), script("a2"), script("a3")],
                num_blocks=None,
                config=cfg,
            ) as (client, serving, _):
                r1 = await client.post(
                    "/v1/responses",
                    json={
                        "model": "tiny",
                        "instructions": "sys",
                        "input": "turn one " + "x" * 400,
                        "max_output_tokens": 4,
                        "store": True,
                        "truncation": "auto",
                    },
                )
                assert r1.status == 200
                id1 = (await r1.json())["id"]
                r2 = await client.post(
                    "/v1/responses",
                    json={
                        "model": "tiny",
                        "previous_response_id": id1,
                        "input": "turn two " + "y" * 400,
                        "max_output_tokens": 4,
                        "truncation": "auto",
                    },
                )
                assert r2.status == 200
                id2 = (await r2.json())["id"]
                r3 = await client.post(
                    "/v1/responses",
                    json={
                        "model": "tiny",
                        "previous_response_id": id2,
                        "input": "turn three " + "z" * 400,
                        "max_output_tokens": 4,
                        "truncation": "auto",
                    },
                )
                assert r3.status == 200
                id3 = (await r3.json())["id"]
                rec3 = serving.sessions.get(id3)
                assert rec3 is not None
                # Uncompacted has 6 turns; persisted session must hold compacted turns
                assert len(rec3.conversation.turns) < 6

        asyncio.run(main())
