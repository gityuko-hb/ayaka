"""Unit and HTTP tests for the session store and stateful OpenAI Responses."""

from __future__ import annotations

import asyncio
import os
import stat
import time
from pathlib import Path
from typing import Any

import pytest

from ayaka.configs.server import ServerConfig
from ayaka.configs.session import SessionConfig
from ayaka.core.errors import ConfigError
from ayaka.entrypoints.cli._settings import server_config
from ayaka.entrypoints.cli.command import _parser  # pyright: ignore[reportPrivateUsage]
from ayaka.entrypoints.conversation import Conversation, ToolCall, ToolSpec, Turn
from ayaka.entrypoints.parsers.output import OutputFormat
from ayaka.entrypoints.server.sessions import (
    DiskSessionStore,
    InMemorySessionStore,
    SessionRecord,
    build_session_store,
    deserialize_conversation,
    serialize_conversation,
)

pytestmark = pytest.mark.unit


def _sample_record(
    response_id: str,
    *,
    created_at: float = 1000.0,
    ttl_seconds: float = 60.0,
    text: str = "hello",
    model: str = "tiny",
    previous_response_id: str | None = None,
) -> SessionRecord:
    conv = Conversation(
        system="be brief",
        turns=(
            Turn(role="user", text=text),
            Turn(
                role="assistant",
                text="calling",
                tool_calls=(ToolCall("call_1", "get_weather", {"city": "Hue"}),),
            ),
            Turn(role="tool", text="sunny", tool_call_id="call_1", name="get_weather"),
            Turn(role="assistant", text="It is sunny."),
        ),
        tools=(ToolSpec("get_weather", "weather", {"type": "object", "properties": {}}),),
    )
    return SessionRecord.build(
        response_id=response_id,
        previous_response_id=previous_response_id,
        model=model,
        conversation=conv,
        response_body={"id": response_id, "object": "response", "status": "completed"},
        prompt_tokens=12,
        created_at=created_at,
        ttl_seconds=ttl_seconds,
    )


class TestSessionConfigAndSerialization:
    def test_invalid_session_config_is_refused(self) -> None:
        with pytest.raises(ConfigError):
            SessionConfig(max_sessions=0)
        with pytest.raises(ConfigError):
            SessionConfig(max_bytes=100)
        with pytest.raises(ConfigError):
            SessionConfig(ttl_seconds=0.0)

    def test_conversation_round_trip_preserves_order_and_tools(self) -> None:
        record = _sample_record("resp_abc123")
        restored = deserialize_conversation(serialize_conversation(record.conversation))
        assert restored == record.conversation

    def test_cli_flags_populate_server_session_config(self, tmp_path: Path) -> None:
        args = _parser().parse_args(
            [
                "serve",
                "model",
                "--session-dir",
                str(tmp_path),
                "--session-max-entries",
                "64",
                "--session-max-mb",
                "16",
                "--session-ttl",
                "120",
            ]
        )
        cfg = server_config(args)
        assert cfg.session.persist_dir == tmp_path
        assert cfg.session.max_sessions == 64
        assert cfg.session.max_bytes == 16 * 1024 * 1024
        assert cfg.session.ttl_seconds == 120.0


class TestInMemoryAndDiskSessionStores:
    def test_in_memory_lru_ttl_and_byte_budget_eviction(self) -> None:
        now = [1000.0]
        cfg = SessionConfig(max_sessions=3, max_bytes=4096, ttl_seconds=10.0)
        store = InMemorySessionStore(cfg, clock=lambda: now[0])

        store.put(_sample_record("resp_1", created_at=1000.0, ttl_seconds=10.0))
        store.put(_sample_record("resp_2", created_at=1000.0, ttl_seconds=10.0))
        store.put(_sample_record("resp_3", created_at=1000.0, ttl_seconds=10.0))
        assert store.count == 3

        # Touch resp_1 so resp_2 becomes the LRU victim
        assert store.get("resp_1") is not None
        store.put(_sample_record("resp_4", created_at=1000.0, ttl_seconds=10.0))
        assert store.get("resp_2") is None
        assert store.get("resp_1") is not None
        assert store.get("resp_4") is not None

        # Byte budget caps memory growth
        big = _sample_record("resp_big", text="x" * 2000, created_at=1000.0, ttl_seconds=10.0)
        store.put(big)
        assert store.total_bytes <= cfg.max_bytes
        assert store.get("resp_big") is not None

        # TTL expiration drops stale entries
        now[0] = 1015.0
        assert store.get("resp_big") is None
        assert store.count == 0
        assert store.total_bytes == 0

    def test_unsafe_response_ids_are_ignored(self, tmp_path: Path) -> None:
        store = build_session_store(SessionConfig(persist_dir=tmp_path))
        bad = _sample_record("../escape")
        store.put(bad)
        assert store.count == 0
        assert store.get("../escape") is None
        assert list(tmp_path.iterdir()) == []

    def test_disk_store_persists_across_restarts_and_enforces_owner_only_mode(
        self, tmp_path: Path
    ) -> None:
        now = [2000.0]
        session_dir = tmp_path / "sessions"
        cfg = SessionConfig(
            max_sessions=2, max_bytes=64 * 1024, ttl_seconds=60.0, persist_dir=session_dir
        )
        first = DiskSessionStore(cfg, clock=lambda: now[0])
        first.put(_sample_record("resp_a", created_at=2000.0, ttl_seconds=60.0))
        first.put(_sample_record("resp_b", created_at=2001.0, ttl_seconds=60.0))
        file_a = session_dir / "resp_a.json"
        assert file_a.is_file()
        if os.name == "posix":
            assert stat.S_IMODE(session_dir.stat().st_mode) == 0o700
            assert stat.S_IMODE(file_a.stat().st_mode) == 0o600
        first.close()

        # Reload into a new store instance
        second = DiskSessionStore(cfg, clock=lambda: now[0])
        assert second.count == 2
        reloaded = second.get("resp_a")
        assert reloaded is not None
        assert reloaded.conversation.system == "be brief"

        # Eviction deletes the evicted file on disk
        second.put(_sample_record("resp_c", created_at=2002.0, ttl_seconds=60.0))
        assert not (session_dir / "resp_b.json").exists()
        assert (session_dir / "resp_c.json").is_file()

        # Explicit delete removes file
        assert second.delete("resp_c") is True
        assert not (session_dir / "resp_c.json").exists()

    def test_put_clears_encoded_bytes_in_memory_and_disk_stores(self, tmp_path: Path) -> None:
        cfg_mem = SessionConfig(max_sessions=4, max_bytes=64 * 1024, ttl_seconds=60.0)
        mem = InMemorySessionStore(cfg_mem, clock=lambda: 1000.0)
        rec = _sample_record("resp_mem", created_at=1000.0, ttl_seconds=60.0)
        assert rec.encoded_bytes is not None
        assert mem.put(rec) is True
        stored_mem = mem.get("resp_mem")
        assert stored_mem is not None
        assert stored_mem.encoded_bytes is None

        disk_dir = tmp_path / "disk"
        cfg_disk = SessionConfig(
            max_sessions=4, max_bytes=64 * 1024, ttl_seconds=60.0, persist_dir=disk_dir
        )
        disk = DiskSessionStore(cfg_disk, clock=lambda: 1000.0)
        rec_disk = _sample_record("resp_disk", created_at=1000.0, ttl_seconds=60.0)
        assert rec_disk.encoded_bytes is not None
        assert disk.put(rec_disk) is True
        stored_disk = disk.get("resp_disk")
        assert stored_disk is not None
        assert stored_disk.encoded_bytes is None
        assert (disk_dir / "resp_disk.json").is_file()

    def test_delete_expired_returns_false_and_cleans_disk(self, tmp_path: Path) -> None:
        now = [1000.0]
        mem = InMemorySessionStore(
            SessionConfig(max_sessions=4, max_bytes=64 * 1024, ttl_seconds=10.0),
            clock=lambda: now[0],
        )
        assert mem.put(_sample_record("resp_exp_m", created_at=1000.0, ttl_seconds=10.0)) is True

        disk_dir = tmp_path / "exp_disk"
        disk = DiskSessionStore(
            SessionConfig(
                max_sessions=4, max_bytes=64 * 1024, ttl_seconds=10.0, persist_dir=disk_dir
            ),
            clock=lambda: now[0],
        )
        assert disk.put(_sample_record("resp_exp_d", created_at=1000.0, ttl_seconds=10.0)) is True
        assert (disk_dir / "resp_exp_d.json").is_file()

        now[0] = 1015.0
        assert mem.delete("resp_exp_m") is False
        assert mem.count == 0
        assert mem.total_bytes == 0

        assert disk.delete("resp_exp_d") is False
        assert not (disk_dir / "resp_exp_d.json").exists()
        assert disk.count == 0
        assert disk.total_bytes == 0

    def test_disk_store_skips_symlinks_and_cleans_stale_tmp_files(self, tmp_path: Path) -> None:
        session_dir = tmp_path / "sessions"
        session_dir.mkdir()
        outside = tmp_path / "secret.json"
        rec = _sample_record("resp_sym", created_at=1000.0, ttl_seconds=60.0)
        outside.write_bytes(rec.serialized_bytes())
        symlink_path = session_dir / "resp_sym.json"
        try:
            symlink_path.symlink_to(outside)
        except OSError:
            pytest.skip("symlinks not supported in this environment")

        stale_tmp = session_dir / ".resp_stale.abc123.tmp"
        stale_tmp.write_text("partial")
        valid_rec = _sample_record("resp_ok", created_at=1000.0, ttl_seconds=60.0)
        (session_dir / "resp_ok.json").write_bytes(valid_rec.serialized_bytes())

        store = DiskSessionStore(
            SessionConfig(
                max_sessions=4, max_bytes=64 * 1024, ttl_seconds=60.0, persist_dir=session_dir
            ),
            clock=lambda: 1001.0,
        )
        assert store.get("resp_sym") is None
        assert store.get("resp_ok") is not None
        assert outside.exists()
        assert symlink_path.is_symlink()
        assert not stale_tmp.exists()


class TestStatefulResponsesHttp:
    def test_stateful_chain_branching_streaming_tool_followup_and_delete(
        self, tmp_path: Path
    ) -> None:
        pytest.importorskip("torch")
        pytest.importorskip("aiohttp")
        from serving_support import read_sse, script, serve, write_long_gpt2

        checkpoint_dir = write_long_gpt2(tmp_path / "long-gpt2")
        tools_fmt = OutputFormat.resolve(tool_calls="hermes")
        tool_script = script(
            "<tool_call>",
            '{"name": "get_weather", "arguments": {"city": "Hue"}}',
            "</tool_call>",
        )
        tool_def = {
            "type": "function",
            "name": "get_weather",
            "description": "weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }

        async def main() -> None:
            scripts = [
                script("ok"),
                tool_script,
                script("Sunny in Hue."),
                script("Alternative branch."),
                script("Streamed follow-up."),
            ]
            async with serve(
                checkpoint_dir,
                output_format=tools_fmt,
                scripts=scripts,
                num_blocks=None,
                config=ServerConfig(session_max_entries=16),
            ) as (client, serving, llm):
                # Standalone store: false leaves store empty
                ephemeral = await client.post(
                    "/v1/responses",
                    json={"model": "tiny", "input": "ephemeral", "max_output_tokens": 4},
                )
                assert ephemeral.status == 200
                eph_body = await ephemeral.json()
                assert eph_body["store"] is False
                assert serving.sessions.count == 0
                assert (await client.get(f"/v1/responses/{eph_body['id']}")).status == 404

                # Turn 1 with store: true and a tool call
                t1_resp = await client.post(
                    "/v1/responses",
                    json={
                        "model": "tiny",
                        "instructions": "be concise",
                        "input": "Weather in Hue?",
                        "tools": [tool_def],
                        "store": True,
                        "max_output_tokens": 32,
                    },
                )
                assert t1_resp.status == 200
                t1 = await t1_resp.json()
                assert t1["store"] is True
                assert t1["previous_response_id"] is None
                call_item = next(item for item in t1["output"] if item["type"] == "function_call")
                call_id = call_item["call_id"]

                # GET /v1/responses/{id} retrieves the stored response
                fetched = await client.get(f"/v1/responses/{t1['id']}")
                assert fetched.status == 200
                assert (await fetched.json())["id"] == t1["id"]

                # Turn 2 sends ONLY function_call_output + previous_response_id
                t2_resp = await client.post(
                    "/v1/responses",
                    json={
                        "model": "tiny",
                        "previous_response_id": t1["id"],
                        "input": [
                            {"type": "function_call_output", "call_id": call_id, "output": "30C"}
                        ],
                        "max_output_tokens": 16,
                    },
                )
                assert t2_resp.status == 200
                t2 = await t2_resp.json()
                assert t2["previous_response_id"] == t1["id"]
                assert t2["store"] is True

                # Verify the stored conversation resolved tool name & preserved system + tools
                rec2 = serving.sessions.get(t2["id"])
                assert rec2 is not None
                assert rec2.conversation.system == "be concise"
                assert [t.name for t in rec2.conversation.tools] == ["get_weather"]
                tool_turn = next(t for t in rec2.conversation.turns if t.role == "tool")
                assert tool_turn.name == "get_weather"
                assert tool_turn.tool_call_id == call_id

                # Branch from t1 independently without mutating t2
                branch_resp = await client.post(
                    "/v1/responses",
                    json={
                        "model": "tiny",
                        "previous_response_id": t1["id"],
                        "input": "Never mind, say hi",
                        "max_output_tokens": 16,
                    },
                )
                assert branch_resp.status == 200
                branch = await branch_resp.json()
                assert branch["previous_response_id"] == t1["id"]
                assert branch["id"] != t2["id"]

                # Streamed turn 3 continues from t2 and stores on completion
                t3_http = await client.post(
                    "/v1/responses",
                    json={
                        "model": "tiny",
                        "previous_response_id": t2["id"],
                        "input": "Thanks!",
                        "stream": True,
                        "max_output_tokens": 16,
                    },
                )
                frames = await read_sse(t3_http)
                t3_done = frames[-1][1]["response"]
                assert t3_done["previous_response_id"] == t2["id"]
                assert serving.sessions.get(t3_done["id"]) is not None

                # DELETE removes stored response
                deleted = await client.delete(f"/v1/responses/{t1['id']}")
                assert deleted.status == 200
                assert (await deleted.json())["deleted"] is True
                assert (await client.get(f"/v1/responses/{t1['id']}")).status == 404
                assert (await client.delete(f"/v1/responses/{t1['id']}")).status == 404
                assert llm is not None

        asyncio.run(main())

    def test_100_turn_stateful_session_keeps_cached_tokens_and_bounded_memory(
        self, tmp_path: Path
    ) -> None:
        """100-turn loop via previous_response_id keeps cached_tokens > 0 with bounded memory."""
        pytest.importorskip("torch")
        pytest.importorskip("aiohttp")
        from serving_support import serve
        from tiny_model import write_tiny_gpt2

        checkpoint = write_tiny_gpt2(tmp_path / "tiny-gpt2")
        max_entries = 8

        async def main() -> None:
            cfg = ServerConfig(
                session_max_entries=max_entries,
                session_max_mb=1,
                overlong_policy="truncate",
            )
            async with serve(checkpoint.directory, config=cfg) as (client, serving, _):
                prev_id: str | None = None
                cached_hits = 0
                for turn in range(100):
                    payload: dict[str, Any] = {
                        "model": "tiny",
                        "input": f"step {turn}",
                        "max_output_tokens": 2,
                        "temperature": 0,
                        "truncation": "auto",
                    }
                    if prev_id is None:
                        payload["instructions"] = "You are a coding assistant."
                        payload["store"] = True
                    else:
                        payload["previous_response_id"] = prev_id
                    resp = await client.post("/v1/responses", json=payload)
                    assert resp.status == 200
                    body = await resp.json()
                    prev_id = str(body["id"])
                    cached = body["usage"]["input_tokens_details"]["cached_tokens"]
                    if turn >= 1 and cached > 0:
                        cached_hits += 1
                    assert serving.sessions.count <= max_entries
                    assert serving.sessions.total_bytes <= cfg.session.max_bytes
                assert cached_hits > 0

        asyncio.run(main())

    def test_multimodal_images_round_trip_and_count_toward_byte_budget(
        self, tmp_path: Path
    ) -> None:
        from ayaka.core.multimodal import ImageInput

        raw_img = b"\x89PNG\r\n\x1a\n" + (b"x" * 2048)
        conv = Conversation(
            system="vision",
            turns=(Turn(role="user", text="see", images=(ImageInput(raw_img, "image/png"),)),),
        )
        record = SessionRecord.build(
            response_id="resp_img",
            previous_response_id=None,
            model="tiny",
            conversation=conv,
            response_body={"id": "resp_img"},
            prompt_tokens=10,
            created_at=1000.0,
            ttl_seconds=60.0,
        )
        # Base64-encoded 2048+ byte image MUST be reflected in byte_size
        assert record.byte_size > len(raw_img)

        # Exceeding max_bytes returns False without storing
        tiny_store = InMemorySessionStore(
            SessionConfig(max_sessions=4, max_bytes=1024, ttl_seconds=60.0),
            clock=lambda: 1000.0,
        )
        assert tiny_store.put(record) is False
        assert tiny_store.count == 0

        # DiskSessionStore round-trips images intact
        disk = DiskSessionStore(
            SessionConfig(
                max_sessions=4, max_bytes=64 * 1024, ttl_seconds=60.0, persist_dir=tmp_path / "img"
            ),
            clock=lambda: 1000.0,
        )
        assert disk.put(record) is True
        disk.close()
        reloaded = DiskSessionStore(
            SessionConfig(
                max_sessions=4, max_bytes=64 * 1024, ttl_seconds=60.0, persist_dir=tmp_path / "img"
            ),
            clock=lambda: 1001.0,
        )
        got = reloaded.get("resp_img")
        assert got is not None
        assert len(got.conversation.turns[0].images) == 1
        assert got.conversation.turns[0].images[0].data == raw_img
        assert got.conversation.turns[0].images[0].media_type == "image/png"

    def test_disk_store_rejects_mismatched_filename_and_preserves_ram_on_write_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        session_dir = tmp_path / "s"
        store = DiskSessionStore(
            SessionConfig(
                max_sessions=4, max_bytes=64 * 1024, ttl_seconds=60.0, persist_dir=session_dir
            ),
            clock=lambda: 1000.0,
        )
        rec_a = _sample_record("resp_a", created_at=1000.0, ttl_seconds=60.0)
        assert store.put(rec_a) is True

        # Simulate disk write failure: existing RAM entry must remain intact
        def boom(*_args: object, **_kwargs: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(Path, "replace", boom)
        rec_b = _sample_record("resp_b", created_at=1001.0, ttl_seconds=60.0)
        with pytest.raises(OSError, match="disk full"):
            store.put(rec_b)
        assert store.get("resp_a") is not None
        assert store.get("resp_b") is None

        # Mismatched filename vs JSON response_id is ignored/unlinked on reload
        bad_file = session_dir / "resp_fake.json"
        bad_file.write_bytes(rec_a.serialized_bytes())
        reloaded = DiskSessionStore(
            SessionConfig(
                max_sessions=4, max_bytes=64 * 1024, ttl_seconds=60.0, persist_dir=session_dir
            ),
            clock=lambda: 1002.0,
        )
        assert not bad_file.exists()
        assert reloaded.get("resp_a") is not None

    def test_merge_preserves_leading_developer_item_and_decouples_response_id(
        self, tmp_path: Path
    ) -> None:
        from ayaka.entrypoints.server.openai.responses import (
            _merge_prior_conversation,
            parse_responses_request,
        )
        from ayaka.entrypoints.wire.reader import JsonObject

        prior = Conversation(
            system="base system",
            turns=(Turn(role="user", text="hi"), Turn(role="assistant", text="hello")),
        )
        incoming = parse_responses_request(
            JsonObject(
                {
                    "model": "tiny",
                    "previous_response_id": "resp_1",
                    "input": [
                        {"role": "developer", "content": "Reply in JSON only"},
                        {"role": "user", "content": "next"},
                    ],
                }
            )
        )
        merged, _ = _merge_prior_conversation(prior, incoming)
        assert merged.system == "base system"
        assert any(t.role == "system" and "Reply in JSON only" in t.text for t in merged.turns)

        # Verify response_id is decoupled from x-request-id on live HTTP
        pytest.importorskip("torch")
        pytest.importorskip("aiohttp")
        from serving_support import script, serve
        from tiny_model import write_tiny_gpt2

        checkpoint = write_tiny_gpt2(tmp_path / "tiny-id")

        async def check_id() -> None:
            async with serve(checkpoint.directory, scripts=[script("ok")]) as (client, _, _):
                resp = await client.post(
                    "/v1/responses",
                    json={
                        "model": "tiny",
                        "input": "hi",
                        "max_output_tokens": 2,
                        "temperature": 0.0,
                        "store": True,
                    },
                )
                assert resp.status == 200
                req_id = resp.headers.get("x-request-id", "")
                body = await resp.json()
                assert body["id"].startswith("resp_")
                assert body["id"] != f"resp_{req_id}"

        asyncio.run(check_id())

    def test_http_delete_expired_store_false_oversized_and_model_mismatch(
        self, tmp_path: Path
    ) -> None:
        pytest.importorskip("torch")
        pytest.importorskip("aiohttp")
        from serving_support import read_sse, script, serve, write_long_gpt2

        checkpoint_dir = write_long_gpt2(tmp_path / "long-gpt2-edge")

        async def main() -> None:
            now = [time.time()]
            scripts = [
                script("first"),
                script("ephemeral"),
                script("streamed ephemeral"),
                script("should not persist"),
                script("streamed oversized"),
                script("expired"),
            ]
            async with serve(checkpoint_dir, scripts=scripts, num_blocks=None) as (
                client,
                serving,
                _,
            ):
                # 1. Turn 1 stored, then store: false with previous_response_id
                t1_http = await client.post(
                    "/v1/responses",
                    json={
                        "model": "tiny",
                        "instructions": "be brief",
                        "input": "hello",
                        "store": True,
                        "max_output_tokens": 8,
                    },
                )
                assert t1_http.status == 200
                t1 = await t1_http.json()

                t2_http = await client.post(
                    "/v1/responses",
                    json={
                        "model": "tiny",
                        "previous_response_id": t1["id"],
                        "input": "ephemeral turn",
                        "store": False,
                        "max_output_tokens": 8,
                    },
                )
                assert t2_http.status == 200
                t2 = await t2_http.json()
                assert t2["store"] is False
                assert t2["previous_response_id"] == t1["id"]
                assert (await client.get(f"/v1/responses/{t2['id']}")).status == 404
                assert (
                    await client.post(
                        "/v1/responses",
                        json={"model": "tiny", "previous_response_id": t2["id"], "input": "next"},
                    )
                ).status == 400

                # Streamed store: false with previous_response_id
                t2s_http = await client.post(
                    "/v1/responses",
                    json={
                        "model": "tiny",
                        "previous_response_id": t1["id"],
                        "input": "ephemeral stream",
                        "store": False,
                        "stream": True,
                        "max_output_tokens": 8,
                    },
                )
                assert t2s_http.status == 200
                t2s_frames = await read_sse(t2s_http)
                t2s_done = t2s_frames[-1][1]["response"]
                assert t2s_done["store"] is False
                assert (await client.get(f"/v1/responses/{t2s_done['id']}")).status == 404

                # 2. Model mismatch on previous_response_id -> 400
                foreign = _sample_record(
                    "resp_other_model", model="other-model", created_at=now[0], ttl_seconds=60.0
                )
                assert serving.sessions.put(foreign) is True
                mismatch = await client.post(
                    "/v1/responses",
                    json={
                        "model": "tiny",
                        "previous_response_id": "resp_other_model",
                        "input": "hi",
                    },
                )
                assert mismatch.status == 400
                err = (await mismatch.json())["error"]
                assert err["param"] == "previous_response_id"
                assert "other-model" in err["message"]
                assert "tiny" in err["message"]

                # 3. Oversized response with store: true -> returns store: false (sync + stream)
                serving.sessions = InMemorySessionStore(
                    SessionConfig(max_sessions=8, max_bytes=1024, ttl_seconds=60.0),
                    clock=lambda: now[0],
                )
                oversized_http = await client.post(
                    "/v1/responses",
                    json={
                        "model": "tiny",
                        "input": "x" * 900,
                        "store": True,
                        "max_output_tokens": 8,
                    },
                )
                assert oversized_http.status == 200
                oversized = await oversized_http.json()
                assert oversized["store"] is False
                assert (await client.get(f"/v1/responses/{oversized['id']}")).status == 404

                oversized_stream_http = await client.post(
                    "/v1/responses",
                    json={
                        "model": "tiny",
                        "input": "y" * 900,
                        "store": True,
                        "stream": True,
                        "max_output_tokens": 8,
                    },
                )
                assert oversized_stream_http.status == 200
                ov_frames = await read_sse(oversized_stream_http)
                ov_done = ov_frames[-1][1]["response"]
                assert ov_done["store"] is False
                assert (await client.get(f"/v1/responses/{ov_done['id']}")).status == 404

                # 4. DELETE on expired session -> 404
                serving.sessions = InMemorySessionStore(
                    SessionConfig(max_sessions=8, max_bytes=64 * 1024, ttl_seconds=10.0),
                    clock=lambda: now[0],
                )
                exp_http = await client.post(
                    "/v1/responses",
                    json={"model": "tiny", "input": "soon expired", "store": True},
                )
                assert exp_http.status == 200
                exp_id = (await exp_http.json())["id"]
                now[0] += 20.0
                del_expired = await client.delete(f"/v1/responses/{exp_id}")
                assert del_expired.status == 404

        asyncio.run(main())
