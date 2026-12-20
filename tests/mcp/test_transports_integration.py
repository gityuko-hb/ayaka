"""The real transports against real peers: a child process, a local HTTP server, a WebSocket."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.mcp.client import McpClient
from ayaka.mcp.config import (
    McpClientConfig,
    McpHttpSource,
    McpProcessSource,
    McpServerConfig,
    McpWebSocketSource,
)
from ayaka.mcp.connection import open_connection
from ayaka.mcp.errors import McpConnectionClosedError, McpProtocolError

if TYPE_CHECKING:
    from aiohttp import web
    from aiohttp.test_utils import TestServer

pytestmark = pytest.mark.integration

STDIO_SERVER = str(Path(__file__).parent.parent / "_support" / "fake_mcp_stdio.py")
MAX_BYTES = 32 * 1024 * 1024


def _process(mode: str = "", **kwargs: Any) -> McpServerConfig:
    source = McpProcessSource(
        command=sys.executable,
        args=(STDIO_SERVER,),
        env={"FAKE_MCP_MODE": mode} if mode else None,
        **kwargs,
    )
    return McpServerConfig(id="stdio", name="stdio", source=source)


async def _open(config: McpServerConfig, **kwargs: Any):
    return await open_connection(
        config, max_message_bytes=MAX_BYTES, connect_timeout=10.0, **kwargs
    )


def test_stdio_round_trip_and_graceful_close() -> None:
    async def main() -> tuple[list[str], str, bool]:
        connection = await _open(_process())
        try:
            tools = [t.name for t in await connection.list_tools()]
            result = await connection.call_tool("echo", {"a": 1})
        finally:
            await connection.close()
        process = connection._transport._process  # type: ignore[attr-defined]
        return tools, result.render(), process.returncode is not None

    tools, text, exited = asyncio.run(main())
    assert tools == ["fast", "slow", "echo", "die", "env"]
    assert text == 'echo:{"a": 1}'
    assert exited


def test_stdio_overlapping_calls_each_get_their_own_answer() -> None:
    async def main() -> list[str]:
        connection = await _open(_process())
        try:
            finished: list[str] = []

            async def call(name: str) -> str:
                text = (await connection.call_tool(name, {})).render()
                finished.append(name)
                return text

            slow, fast = await asyncio.gather(call("slow"), call("fast"))
            assert (slow, fast) == ("slow:{}", "fast:{}")
            return finished
        finally:
            await connection.close()

    assert asyncio.run(main()) == ["fast", "slow"]  # the fast answer did not wait behind the slow


def test_stdio_survives_a_banner_and_a_stderr_flood() -> None:
    """A non-JSON stdout line is skipped; 300 KB on stderr must not block the server."""

    async def main() -> str:
        connection = await _open(_process("banner,stderr_flood"))
        try:
            return (await connection.call_tool("fast", {})).render()
        finally:
            await connection.close()

    assert asyncio.run(main()) == "fast:{}"


def test_stdio_process_exit_is_reported_and_the_client_reconnects_on_the_next_call() -> None:
    async def main() -> str:
        config = McpClientConfig(servers=(_process("die_on_call"),), connect_timeout_secs=10.0)
        async with McpClient(config) as client:
            with pytest.raises(McpConnectionClosedError) as caught:
                await client.call_tool("stdio_die")
            assert "exit code 3" in str(caught.value)
            assert not client.is_connected("stdio")
            return (await client.call_tool("stdio_fast")).render()

    assert asyncio.run(main()) == "fast:{}"


def test_stdio_environment_is_not_inherited_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AYAKA_TEST_SECRET", "hunter2")

    async def read(config: McpServerConfig) -> str:
        connection = await _open(config)
        try:
            return (await connection.call_tool("env", {"name": "AYAKA_TEST_SECRET"})).render()
        finally:
            await connection.close()

    assert asyncio.run(read(_process())) == "hunter2"
    assert asyncio.run(read(_process(inherit_env=False))) == "<unset>"


# --- Streamable HTTP ------------------------------------------------------------------------


def _json(request_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


class HttpPeer:
    """A minimal Streamable-HTTP MCP server that records what the client sent."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str], Any]] = []
        self.expired = False
        self.deleted = False

    async def post(self, request: web.Request) -> web.StreamResponse:
        from aiohttp import web

        body = await request.json()
        self.requests.append(("POST", dict(request.headers), body))
        if self.expired and "Mcp-Session-Id" in request.headers:
            return web.Response(status=404)
        method, rid = body.get("method"), body.get("id")
        if rid is None:
            return web.Response(status=202)
        if method == "initialize":
            result = {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {"listChanged": True}},
                "serverInfo": {"name": "http", "version": "1"},
            }
            return web.json_response(_json(rid, result), headers={"Mcp-Session-Id": "sess-1"})
        if method == "tools/list":
            tool = {"name": "t", "inputSchema": {"type": "object"}}
            return web.json_response(_json(rid, {"tools": [tool]}))
        if body["params"]["name"] == "stream":
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            progress = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}
            await response.write(f"data: {json.dumps(progress)}\n\n".encode())
            answer = _json(rid, {"content": [{"type": "text", "text": "streamed"}]})
            await response.write(f"event: message\r\ndata: {json.dumps(answer)}\r\n\r\n".encode())
            return response
        return web.json_response(_json(rid, {"content": [{"type": "text", "text": "plain"}]}))

    async def get(self, request: web.Request) -> web.StreamResponse:
        from aiohttp import web

        self.requests.append(("GET", dict(request.headers), None))
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        changed = {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}
        await response.write(f"id: 1\ndata: {json.dumps(changed)}\n\n".encode())
        await asyncio.sleep(30)
        return response

    async def delete(self, request: web.Request) -> web.Response:
        from aiohttp import web

        self.deleted = True
        return web.Response()


async def _http_server(peer: HttpPeer) -> TestServer:
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    app = web.Application()
    app.router.add_route("POST", "/mcp", peer.post)
    app.router.add_route("GET", "/mcp", peer.get)
    app.router.add_route("DELETE", "/mcp", peer.delete)
    server = TestServer(app)
    await server.start_server()
    return server


def test_http_session_headers_sse_answer_among_notifications_and_server_push() -> None:
    pytest.importorskip("aiohttp")

    async def main() -> None:
        peer = HttpPeer()
        server = await _http_server(peer)
        changed: list[str] = []
        try:
            config = McpServerConfig(
                id="h",
                source=McpHttpSource(url=str(server.make_url("/mcp"))),
                bearer_token="tok",
            )
            connection = await _open(config, on_tools_changed=changed.append)
            try:
                assert (await connection.call_tool("plain", {})).render() == "plain"
                # the answer arrives after a progress notification, in one event stream
                assert (await connection.call_tool("stream", {})).render() == "streamed"
                for _ in range(50):  # the GET stream pushes tools/list_changed
                    if changed:
                        break
                    await asyncio.sleep(0.02)
            finally:
                await connection.close()
        finally:
            await server.close()
        assert changed == ["h"]
        init_headers = peer.requests[0][1]
        assert init_headers["Authorization"] == "Bearer tok"
        assert "Mcp-Session-Id" not in init_headers
        later = [
            h
            for verb, h, body in peer.requests
            if verb == "POST" and body["method"] != "initialize"
        ]
        assert later
        assert all(h["Mcp-Session-Id"] == "sess-1" for h in later)
        assert all(h["MCP-Protocol-Version"] == "2025-06-18" for h in later)
        assert peer.deleted

    asyncio.run(main())


def test_http_session_expiry_closes_the_connection_so_the_client_reconnects() -> None:
    pytest.importorskip("aiohttp")

    async def main() -> str:
        peer = HttpPeer()
        server = await _http_server(peer)
        try:
            source = McpHttpSource(url=str(server.make_url("/mcp")))
            config = McpClientConfig(servers=(McpServerConfig(id="h", source=source),))
            async with McpClient(config) as client:
                peer.expired = True
                with pytest.raises(McpConnectionClosedError):
                    await client.call_tool("h_t")
                assert not client.is_connected("h")
                peer.expired = False
                return (await client.call_tool("h_t")).render()
        finally:
            await server.close()

    assert asyncio.run(main()) == "plain"


# --- WebSocket ------------------------------------------------------------------------------


def test_websocket_overlapping_calls_and_server_close() -> None:
    aiohttp = pytest.importorskip("aiohttp")
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def main() -> tuple[list[str], str, str]:
        seen_auth: list[str] = []

        async def handler(request: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            seen_auth.append(request.headers.get("Authorization", ""))
            tasks: set[asyncio.Task[None]] = set()

            async def answer(body: dict[str, Any]) -> None:
                if body.get("method") == "tools/call":
                    name = body["params"]["name"]
                    if name == "slow":
                        await asyncio.sleep(0.2)
                    if name == "bye":
                        await ws.close()
                        return
                    result: Any = {"content": [{"type": "text", "text": name}]}
                else:
                    result = {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "ws", "version": "1"},
                    }
                await ws.send_str(json.dumps(_json(body["id"], result)))

            async for frame in ws:
                if frame.type is aiohttp.WSMsgType.TEXT:
                    body = json.loads(frame.data)
                    if "id" in body:
                        task = asyncio.create_task(answer(body))
                        tasks.add(task)
                        task.add_done_callback(tasks.discard)
            return ws

        app = web.Application()
        app.router.add_get("/ws", handler)
        server = TestServer(app)
        await server.start_server()
        try:
            config = McpServerConfig(
                id="w",
                source=McpWebSocketSource(url=str(server.make_url("/ws")).replace("http", "ws")),
                bearer_token="tok",
            )
            connection = await _open(config)
            finished: list[str] = []

            async def call(name: str) -> str:
                text = (await connection.call_tool(name, {})).render()
                finished.append(name)
                return text

            slow, fast = await asyncio.gather(call("slow"), call("fast"))
            with pytest.raises(McpConnectionClosedError):
                await connection.call_tool("bye", {})
            assert not connection.is_open
            await connection.close()
            return finished, slow + fast, seen_auth[0]
        finally:
            await server.close()

    finished, texts, auth = asyncio.run(main())
    assert finished == ["fast", "slow"]
    assert texts == "slowfast"
    assert auth == "Bearer tok"


def test_http_rejects_oversized_body_incrementally() -> None:
    pytest.importorskip("aiohttp")
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def main() -> None:
        async def post(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            rid = body.get("id")
            if rid is None:
                return web.Response(status=202)
            if body.get("method") == "initialize":
                return web.json_response(
                    _json(
                        rid,
                        {
                            "protocolVersion": "2025-06-18",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "big", "version": "1"},
                        },
                    )
                )
            return web.json_response(
                _json(rid, {"content": [{"type": "text", "text": "x" * 4096}]})
            )

        app = web.Application()
        app.router.add_route("POST", "/mcp", post)
        server = TestServer(app)
        await server.start_server()
        try:
            config = McpServerConfig(
                id="big", source=McpHttpSource(url=str(server.make_url("/mcp")))
            )
            conn = await open_connection(config, max_message_bytes=1024, connect_timeout=10.0)
            try:
                with pytest.raises(McpProtocolError, match="exceeds 1024 bytes"):
                    await conn.call_tool("huge", {})
            finally:
                await conn.close()
        finally:
            await server.close()

    asyncio.run(main())


def test_websocket_start_cancellation_closes_client_session() -> None:
    pytest.importorskip("aiohttp")
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from ayaka.mcp.transports.websocket import WebSocketTransport

    async def main() -> None:
        started = asyncio.Event()

        async def slow_upgrade(request: web.Request) -> web.StreamResponse:
            started.set()
            await asyncio.sleep(30)
            return web.Response()

        app = web.Application()
        app.router.add_get("/ws", slow_upgrade)
        server = TestServer(app)
        await server.start_server()
        try:
            source = McpWebSocketSource(
                url=str(server.make_url("/ws")).replace("http", "ws"), timeout_secs=10.0
            )
            transport = WebSocketTransport(source, headers={}, max_message_bytes=4096)
            task = asyncio.create_task(transport.start())
            await asyncio.wait_for(started.wait(), timeout=5.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert transport._http is None
        finally:
            await server.close()

    asyncio.run(main())
