"""Tests for InferenceGrpcServer + GrpcEngineClient seam contract, HTTP serving, and CLI flags."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.server import ServerConfig
from ayaka.core.errors import (
    ConfigError,
    EngineError,
    InvalidRequestError,
    OverloadedError,
    UnsupportedFeatureError,
)
from ayaka.core.outputs import CompletionOutput, RequestOutput, TokenLogprob, Usage
from ayaka.core.params import SamplingParams
from ayaka.core.request import GenerateRequest
from ayaka.core.types import FinishReason, RequestId
from ayaka.engine.async_llm import RequestStream
from ayaka.engine.seam import EngineClient, EngineHealth, EngineInfo, EngineState
from ayaka.entrypoints.cli._flags import build_parser
from ayaka.entrypoints.cli._settings import describe_remote_engine, describe_server
from ayaka.entrypoints.grpc.client import GrpcEngineClient
from ayaka.entrypoints.grpc.inference import INFERENCE_SERVICE_NAME, InferenceGrpcServer
from ayaka.entrypoints.grpc.messages import (
    decode_engine_info,
    deserialize_proto,
    encode_generate_request,
    serialize_proto,
)
from ayaka.entrypoints.parsers.output import OutputFormat
from ayaka.tokenizers.factory import DefaultTokenizerFactory
from ayaka.utils.dtypes import DType
from fake_engine import FakeEngine, script
from tokenizer_fakes import FakeTokenizer, loaded_for, make_service

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine
    from pathlib import Path

    type GrpcRun = Callable[[Coroutine[Any, Any, Any]], Any]

pytestmark = pytest.mark.unit


def _hanging_script() -> list[RequestOutput]:
    return [
        RequestOutput(
            request_id=RequestId("unused"),
            outputs=(CompletionOutput(index=0, text="part", token_ids=(1,)),),
            finished=False,
        )
    ]


def test_grpc_engine_client_seam_contract_and_cancellation(
    tmp_path: Path, grpc_run: GrpcRun
) -> None:
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")

    async def exercise(target: str) -> None:
        info = EngineInfo(max_model_len=512, max_context_tokens=256, prefix_caching=True)
        fake = FakeEngine(
            info,
            [
                script("hello", " world"),
                OverloadedError("busy now"),
                InvalidRequestError("bad req"),
                UnsupportedFeatureError("nope"),
                _hanging_script(),
                _hanging_script(),
            ],
        )
        server = InferenceGrpcServer(fake, target=target)
        bound = await server.start()
        remote = await GrpcEngineClient(bound, watch_interval_seconds=0.05).connect()
        try:
            assert isinstance(remote, EngineClient)
            assert remote.info == info
            assert remote.health().state == fake.health().state

            # 1. Normal stream round-trip
            s1 = await remote.add(
                GenerateRequest(
                    request_id=RequestId("r-ok"),
                    prompt=(1, 2),
                    sampling=SamplingParams(max_tokens=8),
                )
            )
            chunks = [out async for out in s1]
            assert "".join(c.outputs[0].text for c in chunks) == "hello world"
            assert chunks[-1].finished is True

            # 2. Admission errors raise at add()
            with pytest.raises(OverloadedError, match="busy now"):
                await remote.add(
                    GenerateRequest(
                        request_id=RequestId("r-ov"), prompt=(1,), sampling=SamplingParams()
                    )
                )
            with pytest.raises(InvalidRequestError, match="bad req"):
                await remote.add(
                    GenerateRequest(
                        request_id=RequestId("r-inv"), prompt=(1,), sampling=SamplingParams()
                    )
                )
            with pytest.raises(UnsupportedFeatureError, match="nope"):
                await remote.add(
                    GenerateRequest(
                        request_id=RequestId("r-unsup"), prompt=(1,), sampling=SamplingParams()
                    )
                )

            # 3. abort() closes local stream and propagates cancellation remotely
            s_abort = await remote.add(
                GenerateRequest(
                    request_id=RequestId("r-abort"), prompt=(1,), sampling=SamplingParams()
                )
            )
            first = await anext(aiter(s_abort))
            assert first.outputs[0].text == "part"
            remote.abort(RequestId("r-abort"))
            for _ in range(30):
                if RequestId("r-abort") in fake.aborted:
                    break
                await asyncio.sleep(0.01)
            assert RequestId("r-abort") in fake.aborted

            # 4. abort_all() finishes in-flight request with CANCELLED
            s_all = await remote.add(
                GenerateRequest(
                    request_id=RequestId("r-all"), prompt=(1,), sampling=SamplingParams()
                )
            )
            _ = await anext(aiter(s_all))
            remote.abort_all()
            tail = [out async for out in s_all]
            assert tail[-1].finished is True
            assert tail[-1].outputs[0].finish_reason is FinishReason.CANCELLED
        finally:
            await remote.shutdown()
            await server.shutdown()

    grpc_run(exercise("127.0.0.1:0"))
    if sys.platform != "win32":
        grpc_run(exercise(f"unix://{tmp_path / 'ayaka-engine.sock'}"))


def test_http_openai_and_anthropic_serve_over_grpc_engine_client(grpc_run: GrpcRun) -> None:
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")
    pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestClient, TestServer

    from ayaka.entrypoints.server.http import create_app
    from ayaka.entrypoints.server.serving import Serving

    async def main() -> None:
        info = EngineInfo(max_model_len=1024, max_context_tokens=1024, prefix_caching=True)
        fake = FakeEngine(
            info,
            [
                script("<think>", "thought", "</think>", "chat ok"),
                script("responses ok"),
                script("<think>", "thought", "</think>", "anthropic ok"),
            ],
        )
        server = InferenceGrpcServer(fake, target="127.0.0.1:0")
        bound = await server.start()
        remote = await GrpcEngineClient(bound).connect()
        service = make_service()
        serving = Serving(
            ServerConfig(reasoning_parser="think", tool_call_parser="hermes"),
            model_name="tiny-remote",
        )
        serving.attach(
            remote,
            service,
            output_format=OutputFormat.resolve(reasoning="think", tool_calls="hermes"),
        )
        http_server = TestServer(create_app(serving), handler_cancellation=True)
        try:
            async with TestClient(http_server) as client:
                r1 = await client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "hi"}]},
                )
                assert r1.status == 200
                b1 = await r1.json()
                assert b1["choices"][0]["message"]["content"] == "chat ok"
                assert b1["choices"][0]["message"]["reasoning_content"] == "thought"

                r2 = await client.post("/v1/responses", json={"input": "hi"})
                assert r2.status == 200
                b2: dict[str, Any] = await r2.json()
                assert b2["status"] == "completed"

                r3 = await client.post(
                    "/v1/messages",
                    json={
                        "model": "tiny-remote",
                        "max_tokens": 32,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                assert r3.status == 200
                b3: dict[str, Any] = await r3.json()
                assert any(
                    block["type"] == "text" and block["text"] == "anthropic ok"
                    for block in b3["content"]
                )
        finally:
            await serving.shutdown(0.0)
            await server.shutdown()
            service.close()

    grpc_run(main())


def test_grpc_cli_subcommands_and_config_flags() -> None:
    cfg = ServerConfig(engine_grpc="127.0.0.1:50051")
    assert cfg.engine_grpc == "127.0.0.1:50051"

    parser = build_parser()
    a1 = parser.parse_args(["serve", "m", "--engine-grpc", "unix:/tmp/ayaka.sock"])
    assert a1.command == "serve"
    assert a1.engine_grpc == "unix:/tmp/ayaka.sock"

    a2 = parser.parse_args(["engine-server", "m", "--listen", "127.0.0.1:50051"])
    assert a2.command == "engine-server"
    assert a2.listen == "127.0.0.1:50051"

    a3 = parser.parse_args(["render-server", "m", "--listen", "127.0.0.1:50052"])
    assert a3.command == "render-server"
    assert a3.listen == "127.0.0.1:50052"


def test_engine_grpc_startup_logs_remote_device_and_dtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, grpc_run: GrpcRun
) -> None:
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")
    pytest.importorskip("aiohttp")
    from ayaka.entrypoints.cli.serve import serve

    loaded = loaded_for(FakeTokenizer())
    monkeypatch.setattr(DefaultTokenizerFactory, "from_config", staticmethod(lambda _cfg: loaded))
    local_defaults = EngineConfig(
        source=ModelSourceConfig(str(tmp_path)),
        device=DeviceConfig(device="cpu", dtype=DType.FP32),
    )
    server_cfg = ServerConfig(port=0, engine_grpc="127.0.0.1:50051")
    pre_lines = describe_server(server_cfg, local_defaults, "Qwen/Qwen3-8B")
    assert "cpu" not in pre_lines[0]
    assert "fp32" not in pre_lines[0]
    assert "remote engine 127.0.0.1:50051" in pre_lines[0]

    remote_info = EngineInfo(
        max_model_len=8192,
        max_context_tokens=4096,
        prefix_caching=True,
        device="cuda",
        dtype="bf16",
        backends=("flashinfer", "torch"),
        cuda_graph=True,
    )
    remote_line = describe_remote_engine("127.0.0.1:50051", remote_info, "Qwen/Qwen3-8B")
    assert "on cuda in bf16" in remote_line
    assert "flashinfer, torch" in remote_line
    assert "CUDA graphs" in remote_line

    async def main() -> None:
        fake = FakeEngine(remote_info, [script("ok")])
        grpc_server = InferenceGrpcServer(fake, target="127.0.0.1:0")
        bound = await grpc_server.start()
        stop = asyncio.Event()
        said: list[str] = []
        ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()

        def on_ready(_host: str, _port: int) -> None:
            if not ready.done():
                ready.set_result(None)

        task = asyncio.create_task(
            serve(
                ServerConfig(port=0, engine_grpc=bound),
                local_defaults,
                model_name="Qwen/Qwen3-8B",
                say=said.append,
                stop=stop,
                handle_signals=False,
                on_ready=on_ready,
            )
        )
        try:
            await asyncio.wait_for(ready, timeout=15)
            joined = "\n".join(said)
            assert "on cuda in bf16" in joined
            assert "flashinfer, torch" in joined
            assert "CUDA graphs" in joined
            assert "cpu" not in joined
            assert "fp32" not in joined
        finally:
            stop.set()
            await asyncio.wait_for(task, timeout=15)
            await grpc_server.shutdown()

    grpc_run(main())


def test_grpc_disconnect_after_first_token_terminates_stream_and_http(grpc_run: GrpcRun) -> None:
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")
    pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestClient, TestServer

    from ayaka.entrypoints.server.http import create_app
    from ayaka.entrypoints.server.serving import Serving

    info = EngineInfo(max_model_len=1024, max_context_tokens=1024, prefix_caching=True)

    # 1. Seam-level disconnect after first token: reader gets exactly one terminal error output.
    async def seam_disconnect() -> None:
        fake = FakeEngine(info, [_hanging_script()])
        server = InferenceGrpcServer(fake, target="127.0.0.1:0")
        bound = await server.start()
        remote = await GrpcEngineClient(bound, watch_interval_seconds=0.05).connect()
        try:
            stream = await remote.add(
                GenerateRequest(
                    request_id=RequestId("r-drop"),
                    prompt=(1, 2),
                    sampling=SamplingParams(max_tokens=8),
                )
            )
            first = await asyncio.wait_for(anext(aiter(stream)), timeout=2.0)
            assert first.outputs[0].text == "part"
            assert first.finished is False

            reader = asyncio.create_task(anext(aiter(stream)))
            await asyncio.sleep(0.02)
            await server.shutdown(grace=0.0)

            terminal = await asyncio.wait_for(reader, timeout=2.0)
            assert terminal.finished is True
            assert terminal.outputs[0].finish_reason is FinishReason.ERROR
            assert terminal.error is not None
            assert terminal.error.code in {"engine_dead", "cancelled", "engine_error"}
            rest = [out async for out in stream]
            assert rest == []
        finally:
            await remote.shutdown()
            await server.shutdown()

    # 2. HTTP non-streaming: server drops after first token -> returns 503 error, never hangs.
    async def http_non_streaming_disconnect() -> None:
        fake = FakeEngine(info, [_hanging_script()])
        server = InferenceGrpcServer(fake, target="127.0.0.1:0")
        bound = await server.start()
        remote = await GrpcEngineClient(bound, watch_interval_seconds=0.05).connect()
        service = make_service()
        serving = Serving(ServerConfig(keepalive_seconds=0.05), model_name="tiny-remote")
        serving.attach(remote, service)
        http_server = TestServer(create_app(serving), handler_cancellation=True)
        try:
            async with TestClient(http_server) as client:
                req_task = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "hi"}], "stream": False},
                    )
                )
                for _ in range(100):
                    if fake.requests:
                        break
                    await asyncio.sleep(0.01)
                assert fake.requests
                await asyncio.sleep(0.03)  # let first token be emitted over gRPC
                await server.shutdown(grace=0.0)
                resp = await asyncio.wait_for(req_task, timeout=2.0)
                assert resp.status == 503
                body = await resp.json()
                assert "error" in body
        finally:
            await serving.shutdown(0.0)
            await server.shutdown()
            service.close()

    # 3. HTTP SSE streaming: server drops after first token -> emits error event and closes,
    #    never loops forever sending keepalives.
    async def http_sse_disconnect() -> None:
        fake = FakeEngine(info, [_hanging_script()])
        server = InferenceGrpcServer(fake, target="127.0.0.1:0")
        bound = await server.start()
        remote = await GrpcEngineClient(bound, watch_interval_seconds=0.05).connect()
        service = make_service()
        serving = Serving(ServerConfig(keepalive_seconds=0.05), model_name="tiny-remote")
        serving.attach(remote, service)
        http_server = TestServer(create_app(serving), handler_cancellation=True)
        try:
            async with (
                TestClient(http_server) as client,
                client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
                ) as resp,
            ):
                assert resp.status == 200
                seen_part = False
                lines: list[str] = []
                while not seen_part:
                    raw = await asyncio.wait_for(resp.content.readline(), timeout=2.0)
                    assert raw, "SSE ended before first token"
                    line = raw.decode("utf-8")
                    lines.append(line)
                    if '"part"' in line:
                        seen_part = True

                await server.shutdown(grace=0.0)
                tail_bytes = await asyncio.wait_for(resp.content.read(), timeout=2.0)
                full_text = "".join(lines) + tail_bytes.decode("utf-8")
                data_frames = [
                    ln.removeprefix("data: ").strip()
                    for ln in full_text.splitlines()
                    if ln.startswith("data: ")
                ]
                assert data_frames[-1] == "[DONE]"
                error_frames = [
                    json.loads(frame)
                    for frame in data_frames
                    if frame != "[DONE]" and '"error"' in frame
                ]
                assert len(error_frames) == 1
        finally:
            await serving.shutdown(0.0)
            await server.shutdown()
            service.close()

    async def main() -> None:
        await seam_disconnect()
        await http_non_streaming_disconnect()
        await http_sse_disconnect()

    grpc_run(main())


def test_grpc_premature_close_engine_death_abort_and_decode_error(grpc_run: GrpcRun) -> None:
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")
    pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestClient, TestServer

    from ayaka.entrypoints.server.http import create_app
    from ayaka.entrypoints.server.serving import Serving

    info = EngineInfo(max_model_len=1024, max_context_tokens=1024, prefix_caching=True)

    # 1. Server closes underlying stream prematurely without finished=True.
    async def premature_close() -> None:
        fake = FakeEngine(info, [_hanging_script()])
        server = InferenceGrpcServer(fake, target="127.0.0.1:0")
        bound = await server.start()
        remote = await GrpcEngineClient(bound, watch_interval_seconds=0.05).connect()
        try:
            stream = await remote.add(
                GenerateRequest(
                    request_id=RequestId("r-premature"),
                    prompt=(1, 2),
                    sampling=SamplingParams(max_tokens=8),
                )
            )
            first = await asyncio.wait_for(anext(aiter(stream)), timeout=2.0)
            assert first.outputs[0].text == "part"
            # Simulate underlying engine closing the stream without a terminal output.
            fake.abort(RequestId("r-premature"))
            terminal = await asyncio.wait_for(anext(aiter(stream)), timeout=2.0)
            assert terminal.finished is True
            assert terminal.outputs[0].finish_reason is FinishReason.ERROR
            assert terminal.error is not None
            assert terminal.error.code == "engine_error"
            assert [out async for out in stream] == []
        finally:
            await remote.shutdown()
            await server.shutdown()

    # 2. Engine dies mid-stream over gRPC: both HTTP non-streaming and SSE finish cleanly.
    async def engine_dies_mid_stream() -> None:
        fake = FakeEngine(info, [_hanging_script(), _hanging_script()])
        server = InferenceGrpcServer(fake, target="127.0.0.1:0")
        bound = await server.start()
        remote = await GrpcEngineClient(bound, watch_interval_seconds=0.05).connect()
        service = make_service()
        serving = Serving(ServerConfig(keepalive_seconds=0.05), model_name="tiny-remote")
        serving.attach(remote, service)
        http_server = TestServer(create_app(serving), handler_cancellation=True)
        try:
            async with TestClient(http_server) as client:
                non_stream = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "hi"}], "stream": False},
                    )
                )
                sse_resp = await client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
                )
                assert sse_resp.status == 200
                seen = False
                sse_lines: list[str] = []
                while not seen:
                    raw = await asyncio.wait_for(sse_resp.content.readline(), timeout=2.0)
                    assert raw
                    line = raw.decode("utf-8")
                    sse_lines.append(line)
                    if '"part"' in line:
                        seen = True
                for _ in range(100):
                    if len(fake.requests) >= 2:
                        break
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.03)
                fake.die()

                r_non = await asyncio.wait_for(non_stream, timeout=2.0)
                assert r_non.status == 503
                sse_tail = await asyncio.wait_for(sse_resp.content.read(), timeout=2.0)
                await sse_resp.release()
                full_sse = "".join(sse_lines) + sse_tail.decode("utf-8")
                assert "data: [DONE]" in full_sse
                assert '"error"' in full_sse
        finally:
            await serving.shutdown(0.0)
            await server.shutdown()
            service.close()

    # 3. Caller abort() wakes a blocked reader cleanly with no terminal output.
    async def abort_wakes_reader() -> None:
        fake = FakeEngine(info, [_hanging_script()])
        server = InferenceGrpcServer(fake, target="127.0.0.1:0")
        bound = await server.start()
        remote = await GrpcEngineClient(bound, watch_interval_seconds=0.05).connect()
        try:
            stream = await remote.add(
                GenerateRequest(
                    request_id=RequestId("r-wake-abort"),
                    prompt=(1, 2),
                    sampling=SamplingParams(max_tokens=8),
                )
            )
            first = await asyncio.wait_for(anext(aiter(stream)), timeout=2.0)
            assert first.outputs[0].text == "part"

            async def read_rest() -> list[RequestOutput]:
                return [out async for out in stream]

            reader = asyncio.create_task(read_rest())
            await asyncio.sleep(0.02)
            remote.abort(RequestId("r-wake-abort"))
            rest = await asyncio.wait_for(reader, timeout=2.0)
            assert rest == []
        finally:
            await remote.shutdown()
            await server.shutdown()

    # 4. Mid-stream decode error cancels RPC and ends stream with an error output.
    async def mid_stream_decode_error() -> None:
        cancelled = False

        class BrokenCall:
            def __init__(self) -> None:
                self._items: list[dict[str, object]] = [
                    {
                        "request_id": "r-bad",
                        "outputs": [{"index": 0, "text": "ok", "token_ids": [1]}],
                        "finished": False,
                    },
                    {"request_id": "r-bad", "outputs": [{"bad": "missing index"}]},
                ]

            def cancel(self) -> None:
                nonlocal cancelled
                cancelled = True

            def __aiter__(self) -> BrokenCall:
                return self

            async def __anext__(self) -> dict[str, object]:
                if not self._items:
                    raise StopAsyncIteration
                return self._items.pop(0)

        client = GrpcEngineClient("127.0.0.1:1")
        stream = RequestStream(RequestId("r-bad"))
        task = asyncio.create_task(
            client._pump(RequestId("r-bad"), stream, BrokenCall())  # pyright: ignore[reportPrivateUsage]
        )
        try:
            outputs = await asyncio.wait_for(_drain_stream(stream), timeout=2.0)
            await asyncio.wait_for(task, timeout=2.0)
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        assert cancelled is True
        assert [o.finished for o in outputs] == [False, True]
        assert outputs[-1].error is not None
        assert outputs[-1].error.code == "engine_error"
        assert "decode" in outputs[-1].error.message.lower()

    async def main() -> None:
        await premature_close()
        await engine_dies_mid_stream()
        await abort_wakes_reader()
        await mid_stream_decode_error()

    grpc_run(main())


async def _drain_stream(stream: Any) -> list[RequestOutput]:
    return [out async for out in stream]


def test_grpc_long_prompt_does_not_repeat_prompt_token_ids_on_subsequent_chunks(
    monkeypatch: pytest.MonkeyPatch, grpc_run: GrpcRun
) -> None:
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")
    import ayaka.entrypoints.grpc.inference as inference_mod
    from ayaka.entrypoints.grpc.messages import serialize_proto

    def make_script(prompt_ids: tuple[int, ...], count: int = 4) -> list[RequestOutput]:
        prompt_lp = (TokenLogprob(token_id=prompt_ids[1], logprob=-0.2),)
        return [
            RequestOutput(
                request_id=RequestId("unused"),
                prompt_token_ids=prompt_ids,
                outputs=(
                    CompletionOutput(
                        index=0,
                        text=f"t{i}",
                        token_ids=(100 + i,),
                        finish_reason=FinishReason.STOP if i == count - 1 else None,
                    ),
                ),
                finished=i == count - 1,
                usage=Usage(prompt_tokens=len(prompt_ids), completion_tokens=i + 1),
                prompt_logprobs=prompt_lp if i == 0 else None,
            )
            for i in range(count)
        ]

    async def measure_wire_sizes(
        prompt: tuple[int, ...] | str, emitted_prompt_ids: tuple[int, ...]
    ) -> tuple[list[int], list[RequestOutput]]:
        wire_sizes: list[int] = []
        real_serialize = serialize_proto

        def spy_serialize(payload: dict[str, object]) -> bytes:
            raw = real_serialize(payload)
            if "outputs" in payload:
                wire_sizes.append(len(raw))
            return raw

        monkeypatch.setattr(inference_mod, "serialize_proto", spy_serialize)
        info = EngineInfo(max_model_len=65536, max_context_tokens=65536, prefix_caching=True)
        fake = FakeEngine(info, [make_script(emitted_prompt_ids, count=4)])
        server = InferenceGrpcServer(fake, target="127.0.0.1:0")
        bound = await server.start()
        remote = await GrpcEngineClient(bound, watch_interval_seconds=0.05).connect()
        try:
            stream = await remote.add(
                GenerateRequest(
                    request_id=RequestId("r-prompt"),
                    prompt=prompt,
                    sampling=SamplingParams(max_tokens=8),
                )
            )
            outputs = await asyncio.wait_for(_drain_stream(stream), timeout=5.0)
            return wire_sizes, outputs
        finally:
            await remote.shutdown()
            await server.shutdown()

    async def main() -> None:
        short_ids = tuple(range(16))
        long_ids = tuple(range(8192))

        # 1. Pre-tokenized tuple prompt: prompt is never echoed back on chunk 1 or chunk 2+,
        #    yet every decoded chunk keeps the exact prompt_token_ids reference.
        short_tuple_sizes, _ = await measure_wire_sizes(short_ids, short_ids)
        long_tuple_sizes, long_tuple_out = await measure_wire_sizes(long_ids, long_ids)

        assert len(short_tuple_sizes) == 4
        assert len(long_tuple_sizes) == 4
        # Only the integer digit count of usage.prompt_tokens (2 vs 4 chars) can differ.
        assert abs(long_tuple_sizes[0] - short_tuple_sizes[0]) <= 4
        assert abs(long_tuple_sizes[1] - short_tuple_sizes[1]) <= 4
        assert long_tuple_out[0].prompt_token_ids is long_ids
        assert all(out.prompt_token_ids is None for out in long_tuple_out[1:])
        assert long_tuple_out[0].prompt_logprobs is not None

        # 2. Text prompt tokenized on engine side: sent once on chunk 1, omitted on chunks 2+.
        short_str_sizes, _ = await measure_wire_sizes("hi", short_ids)
        long_str_sizes, long_str_out = await measure_wire_sizes("hi", long_ids)

        assert len(long_str_sizes) == 4
        assert long_str_sizes[0] > 30_000  # chunk 1 carries the 8192 token ids once
        assert abs(long_str_sizes[1] - short_str_sizes[1]) <= 4  # chunk 2 does NOT grow with prompt
        assert abs(long_str_sizes[2] - short_str_sizes[2]) <= 4
        assert long_str_out[0].prompt_token_ids == long_ids
        assert all(out.prompt_token_ids is None for out in long_str_out[1:])

    grpc_run(main())


def test_grpc_slow_reader_merges_chunks_and_preserves_metadata_and_abort(
    grpc_run: GrpcRun,
) -> None:
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")

    async def main() -> None:
        prompt = tuple(range(128))
        prompt_lp = (TokenLogprob(token_id=1, logprob=-0.3),)
        many_chunks = [
            RequestOutput(
                request_id=RequestId("unused"),
                prompt_token_ids=prompt,
                outputs=(
                    CompletionOutput(
                        index=0,
                        text=f"{i},",
                        token_ids=(i,),
                        finish_reason=FinishReason.STOP if i == 19 else None,
                    ),
                ),
                finished=i == 19,
                usage=Usage(prompt_tokens=len(prompt), completion_tokens=i + 1),
                prompt_logprobs=prompt_lp if i == 0 else None,
            )
            for i in range(20)
        ]
        info = EngineInfo(max_model_len=1024, max_context_tokens=1024, prefix_caching=True)
        fake = FakeEngine(info, [many_chunks, _hanging_script()])
        server = InferenceGrpcServer(fake, target="127.0.0.1:0")
        bound = await server.start()
        remote = await GrpcEngineClient(bound, watch_interval_seconds=0.05, max_pending=2).connect()
        try:
            # Slow reader: let all 20 chunks arrive into a max_pending=2 stream before reading.
            stream = await remote.add(
                GenerateRequest(
                    request_id=RequestId("r-slow"),
                    prompt=prompt,
                    sampling=SamplingParams(max_tokens=32),
                )
            )
            for _ in range(200):
                if stream.finished:
                    break
                await asyncio.sleep(0.01)
            assert stream.finished is True
            assert stream.merged > 0
            chunks = await asyncio.wait_for(_drain_stream(stream), timeout=2.0)
            assert len(chunks) == 2
            assert "".join(c.outputs[0].text for c in chunks) == "".join(f"{i}," for i in range(20))
            assert chunks[0].prompt_logprobs == prompt_lp
            assert chunks[0].prompt_token_ids is prompt
            assert chunks[-1].finished is True
            assert chunks[-1].usage.completion_tokens == 20

            # Abort still works immediately on a backlogged/hanging stream.
            hanging = await remote.add(
                GenerateRequest(
                    request_id=RequestId("r-slow-abort"),
                    prompt=prompt,
                    sampling=SamplingParams(max_tokens=32),
                )
            )
            await asyncio.sleep(0.03)
            remote.abort(RequestId("r-slow-abort"))
            assert hanging.closed is True
            assert await asyncio.wait_for(_drain_stream(hanging), timeout=2.0) == []
        finally:
            await remote.shutdown()
            await server.shutdown()

    grpc_run(main())


def test_grpc_server_aborts_if_stream_closes_before_final_output_is_delivered(
    grpc_run: GrpcRun,
) -> None:
    grpc = pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")

    class PrematureCloseAfterFinishedEngine(FakeEngine):
        async def add(self, request: GenerateRequest) -> RequestStream:
            self.requests.append(request)
            stream = RequestStream(request.request_id)
            stream.put(
                RequestOutput(
                    request_id=request.request_id,
                    outputs=(CompletionOutput(index=0, text="part", token_ids=(1,)),),
                    finished=False,
                )
            )
            stream.put(
                RequestOutput(
                    request_id=request.request_id,
                    outputs=(
                        CompletionOutput(
                            index=0,
                            text="done",
                            token_ids=(2,),
                            finish_reason=FinishReason.STOP,
                        ),
                    ),
                    finished=True,
                )
            )
            # stream.finished is True, but close() drops buffered outputs before _generate yields.
            stream.close()
            return stream

    async def main() -> None:
        info = EngineInfo(max_model_len=1024, max_context_tokens=1024, prefix_caching=True)
        server = InferenceGrpcServer(PrematureCloseAfterFinishedEngine(info), target="127.0.0.1:0")
        bound = await server.start()
        channel = grpc.aio.insecure_channel(bound)
        try:
            rpc = channel.unary_stream(
                f"/{INFERENCE_SERVICE_NAME}/Generate",
                request_serializer=serialize_proto,
                response_deserializer=deserialize_proto,
            )
            req = GenerateRequest(
                request_id=RequestId("r-closed-after-finished"),
                prompt=(1, 2),
                sampling=SamplingParams(max_tokens=8),
            )
            call = rpc(encode_generate_request(req))
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                _ = [item async for item in call]
            assert exc_info.value.code() == grpc.StatusCode.INTERNAL
            assert "closed before final output" in (exc_info.value.details() or "")
        finally:
            await channel.close()
            await server.shutdown()

    grpc_run(main())


def test_grpc_client_add_rejects_after_shutdown_during_initial_metadata(
    grpc_run: GrpcRun,
) -> None:
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")

    async def main() -> None:
        started = asyncio.Event()
        release = asyncio.Event()

        class DelayedMetadataCall:
            def __init__(self) -> None:
                self.cancelled = False

            async def initial_metadata(self) -> tuple[tuple[str, str], ...]:
                started.set()
                await release.wait()
                return (("x-ayaka-admitted", "1"),)

            async def read(self) -> None:
                return None

            def cancel(self) -> None:
                self.cancelled = True

        fake_call = DelayedMetadataCall()
        client = GrpcEngineClient("127.0.0.1:1")
        client._health = EngineHealth(state=EngineState.RUNNING, progress_at=0.0, busy=False)  # pyright: ignore[reportPrivateUsage]
        client._generate_rpc = lambda _payload: fake_call  # pyright: ignore[reportPrivateUsage]

        req = GenerateRequest(
            request_id=RequestId("r-add-race"),
            prompt=(1, 2),
            sampling=SamplingParams(max_tokens=4),
        )
        add_task = asyncio.create_task(client.add(req))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        await client.shutdown()
        release.set()

        with pytest.raises(EngineError, match="shut down"):
            await asyncio.wait_for(add_task, timeout=2.0)
        assert fake_call.cancelled is True
        assert client._streams == {}  # pyright: ignore[reportPrivateUsage]

    grpc_run(main())


def test_grpc_client_pump_finally_checks_stream_identity_before_popping(
    grpc_run: GrpcRun,
) -> None:
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")

    async def main() -> None:
        started = asyncio.Event()

        class BlockingCall:
            def cancel(self) -> None:
                return None

            def __aiter__(self) -> BlockingCall:
                return self

            async def __anext__(self) -> dict[str, object]:
                started.set()
                await asyncio.Event().wait()
                raise StopAsyncIteration

        client = GrpcEngineClient("127.0.0.1:1")
        req_id = RequestId("r-reused")
        old_stream = RequestStream(req_id)
        old_call = BlockingCall()
        old_task = asyncio.create_task(client._pump(req_id, old_stream, old_call))  # pyright: ignore[reportPrivateUsage]
        client._streams[req_id] = (old_stream, old_task, old_call)  # pyright: ignore[reportPrivateUsage]
        await asyncio.wait_for(started.wait(), timeout=2.0)

        # Simulate abort(req_id) followed by reusing req_id before old_task's finally runs.
        old_task.cancel()
        new_stream = RequestStream(req_id)
        new_task = asyncio.create_task(asyncio.sleep(0))
        new_call = BlockingCall()
        client._streams[req_id] = (new_stream, new_task, new_call)  # pyright: ignore[reportPrivateUsage]

        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(old_task, timeout=2.0)
        await new_task

        entry = client._streams.get(req_id)  # pyright: ignore[reportPrivateUsage]
        assert entry is not None
        assert entry[0] is new_stream

    grpc_run(main())


def test_serve_remote_closes_owned_tokenizer_on_exit_and_warmup_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, grpc_run: GrpcRun
) -> None:
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")
    pytest.importorskip("aiohttp")
    from ayaka.entrypoints.cli.serve import serve
    from ayaka.tokenizers.service import TokenizerService

    local_defaults = EngineConfig(
        source=ModelSourceConfig(str(tmp_path)),
        device=DeviceConfig(device="cpu", dtype=DType.FP32),
    )
    remote_info = EngineInfo(
        max_model_len=512,
        max_context_tokens=512,
        prefix_caching=True,
        device="cpu",
        dtype="fp32",
        backends=("torch",),
        cuda_graph=False,
    )
    closed_calls = 0
    orig_close = TokenizerService.close

    def spy_close(self: TokenizerService) -> None:
        nonlocal closed_calls
        closed_calls += 1
        orig_close(self)

    monkeypatch.setattr(
        DefaultTokenizerFactory,
        "from_config",
        staticmethod(lambda _cfg: loaded_for(FakeTokenizer())),
    )
    monkeypatch.setattr(TokenizerService, "close", spy_close)

    async def clean_shutdown() -> None:
        fake = FakeEngine(remote_info, [script("ok")])
        grpc_server = InferenceGrpcServer(fake, target="127.0.0.1:0")
        bound = await grpc_server.start()
        stop = asyncio.Event()
        ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()

        def on_ready(_host: str, _port: int) -> None:
            if not ready.done():
                ready.set_result(None)

        task = asyncio.create_task(
            serve(
                ServerConfig(port=0, engine_grpc=bound),
                local_defaults,
                model_name="remote-model",
                stop=stop,
                handle_signals=False,
                on_ready=on_ready,
            )
        )
        try:
            await asyncio.wait_for(ready, timeout=15)
        finally:
            stop.set()
            await asyncio.wait_for(task, timeout=15)
            await grpc_server.shutdown()

    grpc_run(clean_shutdown())
    assert closed_calls == 1

    # Also verify tokenizer.close() runs when _warm_up raises.
    async def warmup_failure() -> None:
        fake = FakeEngine(remote_info, [EngineError("warm-up failed")])
        grpc_server = InferenceGrpcServer(fake, target="127.0.0.1:0")
        bound = await grpc_server.start()
        try:
            with pytest.raises(EngineError, match="warm-up failed"):
                await serve(
                    ServerConfig(port=0, engine_grpc=bound),
                    local_defaults,
                    model_name="remote-model",
                    handle_signals=False,
                )
        finally:
            await grpc_server.shutdown()

    grpc_run(warmup_failure())
    assert closed_calls == 2


def test_serve_engine_grpc_shuts_down_llm_and_restores_signals_if_server_shutdown_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, grpc_run: GrpcRun
) -> None:
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")
    import signal

    import ayaka.engine.async_llm as async_llm_mod
    import ayaka.engine.build as build_mod
    import ayaka.entrypoints.grpc.runners as runners_mod

    llm_shutdown_called = False

    class _FakeCore:
        info = EngineInfo(
            max_model_len=128,
            max_context_tokens=128,
            prefix_caching=False,
            device="cpu",
            dtype="fp32",
        )

    class _FakeAsyncLLM:
        def __init__(self, _core: object) -> None:
            pass

        def start(self) -> None:
            pass

        async def shutdown(self, _drain: float = 0.0) -> None:
            nonlocal llm_shutdown_called
            _ = _drain
            llm_shutdown_called = True

    class _BoomInferenceServer:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        async def start(self) -> str:
            return "127.0.0.1:0"

        async def shutdown(self, grace: float = 5.0) -> None:
            _ = grace
            raise RuntimeError("inference server shutdown boom")

    monkeypatch.setattr(build_mod, "build_engine", lambda _cfg: _FakeCore())
    monkeypatch.setattr(async_llm_mod, "AsyncLLM", _FakeAsyncLLM)
    monkeypatch.setattr(runners_mod, "InferenceGrpcServer", _BoomInferenceServer)

    orig_int = signal.getsignal(signal.SIGINT)
    orig_term = signal.getsignal(signal.SIGTERM)
    stop = asyncio.Event()
    stop.set()

    with pytest.raises(RuntimeError, match="inference server shutdown boom"):
        grpc_run(
            runners_mod.serve_engine_grpc(
                EngineConfig(
                    source=ModelSourceConfig(str(tmp_path)),
                    device=DeviceConfig(device="cpu", dtype=DType.FP32),
                ),
                listen="127.0.0.1:0",
                stop=stop,
            )
        )

    assert llm_shutdown_called is True
    assert signal.getsignal(signal.SIGINT) is orig_int
    assert signal.getsignal(signal.SIGTERM) is orig_term


def test_serve_rejects_record_with_engine_grpc(tmp_path: Path, grpc_run: GrpcRun) -> None:
    pytest.importorskip("aiohttp")
    from ayaka.entrypoints.cli.command import main as cli_main
    from ayaka.entrypoints.cli.serve import serve

    exit_code = cli_main(
        [
            "serve",
            str(tmp_path),
            "--engine-grpc",
            "127.0.0.1:50051",
            "--record",
            str(tmp_path / "rec"),
        ]
    )
    assert exit_code != 0

    async def call_serve() -> None:
        cfg = EngineConfig(
            source=ModelSourceConfig(str(tmp_path)),
            device=DeviceConfig(device="cpu", dtype=DType.FP32),
        )
        await serve(
            ServerConfig(port=0, engine_grpc="127.0.0.1:50051"),
            cfg,
            model_name="m",
            handle_signals=False,
            record=tmp_path / "rec",
        )

    with pytest.raises(ConfigError, match="--record is not supported with --engine-grpc") as info:
        grpc_run(call_serve())
    assert info.value.code == "INVALID_COMBINATION"


def test_grpc_health_rebases_remote_monotonic_clock_across_offsets(
    monkeypatch: pytest.MonkeyPatch, grpc_run: GrpcRun
) -> None:
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")
    pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestClient, TestServer

    from ayaka.entrypoints.grpc import client as grpc_client_mod
    from ayaka.entrypoints.grpc import inference as grpc_inference_mod
    from ayaka.entrypoints.server import serving as server_serving_mod
    from ayaka.entrypoints.server.http import create_app
    from ayaka.entrypoints.server.serving import Serving

    info = EngineInfo(max_model_len=1024, max_context_tokens=1024, prefix_caching=True)

    # Independent fake monotonic clocks for the engine server host and HTTP gateway host.
    clocks = {"server": 100.0, "client": 3700.0}

    class _Clock:
        def __init__(self, key: str) -> None:
            self._key = key

        def monotonic(self) -> float:
            return clocks[self._key]

        def time(self) -> float:
            return 1_700_000_000.0

    monkeypatch.setattr(grpc_inference_mod, "time", _Clock("server"))
    monkeypatch.setattr(grpc_client_mod, "time", _Clock("client"))
    monkeypatch.setattr(server_serving_mod, "time", _Clock("client"))

    class _ClockedFakeEngine(FakeEngine):
        def __init__(self, engine_info: EngineInfo, initial_health: EngineHealth) -> None:
            super().__init__(engine_info, [])
            self.current_health = initial_health

        def health(self) -> EngineHealth:
            return self.current_health

    async def main() -> None:
        # Remote server clock is 3600s behind client, engine made progress 1s ago.
        fake = _ClockedFakeEngine(
            info,
            EngineHealth(state=EngineState.RUNNING, progress_at=99.0, busy=True),
        )
        server = InferenceGrpcServer(fake, target="127.0.0.1:0")
        bound = await server.start()
        remote = await GrpcEngineClient(bound, watch_interval_seconds=0.02).connect()
        recovered = asyncio.Event()
        orig_apply = remote._apply_remote_health  # pyright: ignore[reportPrivateUsage]

        def _spy_apply(
            raw_payload: dict[str, object], *, snapshot_observed_at: float | None = None
        ) -> EngineHealth:
            updated = orig_apply(raw_payload, snapshot_observed_at=snapshot_observed_at)
            if clocks["server"] == 100_125.0 and updated.progress_at == pytest.approx(14.5):
                recovered.set()
            return updated

        monkeypatch.setattr(remote, "_apply_remote_health", _spy_apply)
        service = make_service()
        serving = Serving(ServerConfig(stall_seconds=60.0), model_name="tiny-remote")
        serving.attach(remote, service)
        http_server = TestServer(create_app(serving), handler_cancellation=True)
        try:
            async with TestClient(http_server) as http_client:
                # 1. Remote clock far behind (-3600s): 1s progress age must NOT false-stall.
                assert serving.progress_age() == pytest.approx(1.0)
                resp_ok = await http_client.get("/health")
                assert resp_ok.status == 200
                assert (await resp_ok.json())["status"] == "ready"

                # 2. Remote clock far ahead (+100000s), local uptime only 10s, stalled 120s.
                clocks["server"] = 100_120.0
                clocks["client"] = 10.0
                fake.current_health = EngineHealth(
                    state=EngineState.RUNNING, progress_at=100_000.0, busy=True
                )
                await remote.fetch_health()
                assert serving.progress_age() == pytest.approx(120.0)
                resp_stalled = await http_client.get("/health")
                assert resp_stalled.status == 503
                assert (await resp_stalled.json())["status"] == "stalled"

                # 3. WatchEngineState stream update recovers when server makes fresh progress.
                clocks["server"] = 100_125.0
                clocks["client"] = 15.0
                fake.current_health = EngineHealth(
                    state=EngineState.RUNNING, progress_at=100_124.5, busy=True
                )
                await asyncio.wait_for(recovered.wait(), timeout=2.0)
                assert serving.progress_age() == pytest.approx(0.5)
                resp_recovered = await http_client.get("/health")
                assert resp_recovered.status == 200

                # 4. Legacy server payload without observed_at / progress_age_seconds.
                clocks["client"] = 50.0
                orig_apply({"state": "running", "progress_at": 999_999.0, "busy": True})
                assert serving.progress_age() == pytest.approx(0.0)
                clocks["client"] = 120.0
                orig_apply({"state": "running", "progress_at": 999_999.0, "busy": True})
                assert serving.progress_age() == pytest.approx(70.0)
        finally:
            await serving.shutdown(0.0)
            await server.shutdown()
            service.close()

    grpc_run(main())


def test_grpc_watch_state_propagates_live_info_updates_after_resize(
    grpc_run: GrpcRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")
    import ayaka.entrypoints.grpc.client as client_mod

    initial = EngineInfo(
        max_model_len=128,
        max_context_tokens=64,
        prefix_caching=True,
        device="cuda",
        dtype="fp16",
        backends=("torch",),
        cuda_graph=True,
    )
    resized = EngineInfo(
        max_model_len=128,
        max_context_tokens=96,
        prefix_caching=True,
        device="cuda",
        dtype="fp16",
        backends=("torch",),
        cuda_graph=False,
    )

    async def main() -> None:
        updated = asyncio.Event()
        orig_decode = decode_engine_info

        def spy_decode(payload: dict[str, object]) -> EngineInfo:
            decoded = orig_decode(payload)
            if not decoded.cuda_graph and decoded.max_context_tokens == 96:
                updated.set()
            return decoded

        monkeypatch.setattr(client_mod, "decode_engine_info", spy_decode)
        fake = FakeEngine(initial, [script("ok")])
        server = InferenceGrpcServer(fake, target="127.0.0.1:0")
        target = await server.start()
        client = GrpcEngineClient(target, watch_interval_seconds=0.02)
        await client.connect()
        try:
            assert client.info.cuda_graph is True
            assert client.info.max_context_tokens == 64

            fake.info = resized
            await asyncio.wait_for(updated.wait(), timeout=2.0)
            assert client.info.cuda_graph is False
            assert client.info.max_context_tokens == 96
        finally:
            await client.shutdown()
            await server.shutdown()

    grpc_run(main())
