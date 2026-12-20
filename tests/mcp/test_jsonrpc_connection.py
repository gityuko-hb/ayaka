"""JSON-RPC session and connection behaviour over an in-memory transport."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from ayaka.mcp.config import McpProcessSource, McpServerConfig
from ayaka.mcp.connection import McpConnection
from ayaka.mcp.errors import (
    McpConnectionClosedError,
    McpProtocolError,
    McpServerError,
    McpTimeoutError,
)
from ayaka.mcp.jsonrpc import JsonRpcSession
from mcp_fakes import FakeServer, ScriptedTransport, reply, tool_dict

pytestmark = pytest.mark.unit


def _session(transport: ScriptedTransport, **kwargs: Any) -> JsonRpcSession:
    return JsonRpcSession(transport, default_timeout=kwargs.pop("default_timeout", 1.0), **kwargs)


def test_overlapping_requests_get_their_own_answers_even_out_of_order() -> None:
    """Responses are matched by request id even when answers arrive out of order."""

    async def main() -> tuple[Any, ...]:
        held: list[dict[str, Any]] = []

        async def handler(transport: ScriptedTransport, message: Any) -> None:
            held.append(message)
            if len(held) == 2:  # answer the second request first
                for m in reversed(held):
                    reply(transport, m, {"echo": m["params"]["n"]})

        session = _session(ScriptedTransport(handler))
        return await asyncio.gather(session.request("x", {"n": 1}), session.request("x", {"n": 2}))

    assert asyncio.run(main()) == [{"echo": 1}, {"echo": 2}]


def test_notifications_are_routed_and_server_pings_are_answered() -> None:
    async def main() -> tuple[list[str], list[dict[str, Any]]]:
        transport = ScriptedTransport()
        seen: list[str] = []
        _session(transport, on_notification=lambda method, params: seen.append(method))
        transport.push({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
        transport.push({"jsonrpc": "2.0", "id": "s1", "method": "ping"})
        transport.push({"jsonrpc": "2.0", "id": 9, "method": "roots/list"})
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        return seen, transport.sent

    seen, sent = asyncio.run(main())
    assert seen == ["notifications/tools/list_changed"]
    assert sent[0]["result"] == {}
    assert sent[0]["id"] == "s1"
    assert sent[1]["error"]["code"] == -32601


def test_timeout_raises_and_tells_the_server_to_cancel() -> None:
    async def main() -> ScriptedTransport:
        transport = ScriptedTransport()
        session = _session(transport)
        with pytest.raises(McpTimeoutError):
            await session.request("tools/call", timeout_secs=0.05)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert session.pending_count == 0
        return transport

    transport = asyncio.run(main())
    cancel = transport.sent[-1]
    assert cancel["method"] == "notifications/cancelled"
    assert cancel["params"] == {"requestId": 1, "reason": "timeout"}


def test_initialize_is_never_cancelled() -> None:
    async def main() -> list[str]:
        transport = ScriptedTransport()
        session = _session(transport)
        with pytest.raises(McpTimeoutError):
            await session.request("initialize", timeout_secs=0.02, cancellable=False)
        await asyncio.sleep(0.01)
        return transport.methods()

    assert asyncio.run(main()) == ["initialize"]


def test_caller_cancellation_is_forwarded_to_the_server() -> None:
    async def main() -> list[str]:
        transport = ScriptedTransport()
        session = _session(transport)
        task = asyncio.create_task(session.request("tools/call"))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.01)
        return transport.methods()

    assert asyncio.run(main()) == ["tools/call", "notifications/cancelled"]


def test_closing_the_transport_fails_every_pending_request_at_once() -> None:
    async def main() -> list[BaseException | Any]:
        transport = ScriptedTransport()
        session = _session(transport)
        tasks = [asyncio.create_task(session.request("x")) for _ in range(3)]
        await asyncio.sleep(0.01)
        transport.drop()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        with pytest.raises(McpConnectionClosedError):
            await session.request("y")
        return results

    assert all(isinstance(r, McpConnectionClosedError) for r in asyncio.run(main()))


def test_server_error_keeps_its_code_and_a_missing_answer_is_a_protocol_error() -> None:
    async def main() -> None:
        async def handler(transport: ScriptedTransport, message: Any) -> None:
            transport.push(
                {"id": message["id"], "error": {"code": -32602, "message": "bad", "data": {"a": 1}}}
            )

        session = _session(ScriptedTransport(handler))
        with pytest.raises(McpServerError) as caught:
            await session.request("x")
        assert caught.value.rpc_code == -32602
        assert caught.value.context["data"] == {"a": 1}

        inline = _session(ScriptedTransport(None, inline=True))
        with pytest.raises(McpProtocolError):
            await inline.request("x")

    asyncio.run(main())


def _config() -> McpServerConfig:
    return McpServerConfig(id="s", name="S", source=McpProcessSource(command="c"))


async def _open(server: FakeServer, **kwargs: Any) -> tuple[McpConnection, ScriptedTransport]:
    transport = ScriptedTransport(server)
    connection = McpConnection(_config(), transport, request_timeout=1.0, **kwargs)
    await connection.connect(timeout_secs=1.0)
    return connection, transport


def test_handshake_sends_empty_client_capabilities_and_initialized() -> None:
    async def main() -> tuple[FakeServer, ScriptedTransport, McpConnection]:
        server = FakeServer()
        connection, transport = await _open(server)
        return server, transport, connection

    server, transport, connection = asyncio.run(main())
    assert server.init_params is not None
    assert server.init_params["capabilities"] == {}
    assert server.init_params["clientInfo"]["name"] == "ayaka"
    assert transport.methods() == ["initialize", "notifications/initialized"]
    assert transport.protocol_version == "2025-06-18"
    assert connection.is_open


def test_an_unknown_protocol_revision_is_refused_and_the_transport_closed() -> None:
    async def main() -> ScriptedTransport:
        transport = ScriptedTransport(FakeServer(version="1999-01-01"))
        connection = McpConnection(_config(), transport, request_timeout=1.0)
        with pytest.raises(McpProtocolError):
            await connection.connect(timeout_secs=1.0)
        return transport

    assert asyncio.run(main()).closed


def test_connect_timeout_is_reported_as_a_timeout() -> None:
    async def main() -> None:
        connection = McpConnection(_config(), ScriptedTransport(), request_timeout=1.0)
        with pytest.raises(McpTimeoutError):
            await connection.connect(timeout_secs=0.05)

    asyncio.run(main())


def test_tool_listing_follows_pages_so_a_long_list_is_not_cut() -> None:
    async def main() -> tuple[list[str], list[str]]:
        server = FakeServer(tools=[tool_dict(f"t{i}") for i in range(5)], page_size=2)
        connection, transport = await _open(server)
        tools = await connection.list_tools()
        return [t.name for t in tools], transport.methods()

    names, methods = asyncio.run(main())
    assert names == ["t0", "t1", "t2", "t3", "t4"]
    assert methods.count("tools/list") == 3


def test_a_repeated_cursor_is_a_protocol_error_not_an_endless_loop() -> None:
    async def main() -> None:
        connection, _ = await _open(FakeServer(tools=[tool_dict("t")], repeat_cursor=True))
        with pytest.raises(McpProtocolError):
            await connection.list_tools()

    asyncio.run(main())


def test_a_server_without_a_tools_capability_lists_nothing_instead_of_failing() -> None:
    async def main() -> tuple[tuple[Any, ...], list[str]]:
        connection, transport = await _open(FakeServer(capabilities={}))
        return await connection.list_tools(), transport.methods()

    tools, methods = asyncio.run(main())
    assert tools == ()
    assert "tools/list" not in methods


def test_list_changed_calls_back_and_resources_keep_every_part() -> None:
    async def main() -> tuple[list[str], int]:
        changed: list[str] = []
        server = FakeServer(capabilities={"tools": {}, "resources": {}})
        connection, transport = await _open(server, on_tools_changed=changed.append)
        transport.push({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
        parts = await connection.read_resource("file:///a")
        return changed, len(parts)

    assert asyncio.run(main()) == (["s"], 2)


def test_boolean_id_does_not_resolve_integer_request_and_nested_batches_are_ignored() -> None:
    async def main() -> Any:
        async def handler(transport: ScriptedTransport, message: Any) -> None:
            # Deeply nested array must not recurse or crash
            nested: Any = {"jsonrpc": "2.0", "id": message["id"], "result": {"nested": True}}
            for _ in range(500):
                nested = [nested]
            transport.push(nested)
            # Boolean True == 1 in Python, must not match integer request id 1
            transport.push({"jsonrpc": "2.0", "id": True, "result": {"wrong": True}})
            reply(transport, message, {"ok": True})

        session = _session(ScriptedTransport(handler))
        return await session.request("x")

    assert asyncio.run(main()) == {"ok": True}


def test_close_cancels_and_awaits_stuck_background_cancel_tasks() -> None:
    async def main() -> bool:
        blocked = asyncio.Event()
        cancelled = False

        async def handler(transport: ScriptedTransport, message: Any) -> None:
            nonlocal cancelled
            if message.get("method") == "notifications/cancelled":
                blocked.set()
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    cancelled = True
                    raise

        session = _session(ScriptedTransport(handler))
        with pytest.raises(McpTimeoutError):
            await session.request("slow", timeout_secs=0.02)
        await asyncio.wait_for(blocked.wait(), timeout=1.0)
        await session.close()
        return cancelled

    assert asyncio.run(main()) is True
