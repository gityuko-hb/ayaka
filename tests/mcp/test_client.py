"""McpClient behaviour over fake connections: start-up, registry, concurrency, reconnect."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from ayaka.core.errors import InvalidRequestError
from ayaka.mcp.client import McpClient, McpServerState
from ayaka.mcp.config import McpClientConfig, McpProcessSource, McpServerConfig
from ayaka.mcp.errors import (
    McpConnectionClosedError,
    McpError,
    McpPermissionError,
    McpToolNotFoundError,
    McpTransportError,
)
from ayaka.mcp.tools import ToolCallContext, ToolPermission
from ayaka.mcp.types import McpTextContent, McpToolResult
from mcp_fakes import FakeFactory

pytestmark = pytest.mark.unit


def _server(server_id: str, **kwargs: Any) -> McpServerConfig:
    return McpServerConfig(id=server_id, source=McpProcessSource(command="x"), **kwargs)


def _client(servers: list[McpServerConfig], factory: FakeFactory, **config: Any) -> McpClient:
    return McpClient(McpClientConfig(servers=tuple(servers), **config), connection_factory=factory)


def test_start_up_costs_the_slowest_server_not_the_sum() -> None:
    async def main() -> float:
        factory = FakeFactory({"a": ["t"], "b": ["t"], "c": ["t"]}, connect_delay=0.2)
        client = _client([_server("a"), _server("b"), _server("c")], factory)
        started = time.perf_counter()
        async with client:
            assert client.tool_count() == 3
        return time.perf_counter() - started

    assert asyncio.run(main()) < 0.45  # sequential would be 0.6


def test_a_broken_server_does_not_take_the_others_down() -> None:
    async def main() -> None:
        factory = FakeFactory({"good": ["t"], "bad": ["t"]})
        factory.fail["bad"] = McpTransportError("refused")
        async with _client([_server("good"), _server("bad")], factory) as client:
            assert client.registry.names == ("good_t",)
            states = {s.server_id: (s.state, s.error) for s in client.status()}
            assert states["good"][0] is McpServerState.CONNECTED
            assert states["bad"] == (McpServerState.FAILED, "refused")

    asyncio.run(main())


def test_a_required_server_failing_aborts_start_up_and_closes_the_rest() -> None:
    async def main() -> FakeFactory:
        factory = FakeFactory({"good": ["t"], "bad": ["t"]})
        factory.fail["bad"] = McpTransportError("refused")
        client = _client([_server("good"), _server("bad", required=True)], factory)
        with pytest.raises(McpError) as caught:
            await client.initialize()
        assert caught.value.context["failures"] == {"bad": "refused"}
        assert client.server_count() == 0
        return factory

    assert asyncio.run(main()).latest("good").closed


def test_tools_stay_visible_while_a_refresh_is_running_and_a_failed_server_keeps_its_tools() -> (
    None
):
    async def main() -> None:
        factory = FakeFactory({"a": ["old"], "b": ["keep"]})
        async with _client([_server("a"), _server("b")], factory) as client:
            slow = factory.latest("a")
            original = slow.list_tools

            async def delayed():
                await asyncio.sleep(0.1)
                slow.names = ["new"]
                return await original()

            slow.list_tools = delayed  # type: ignore[method-assign]
            factory.latest("b").list_error = McpTransportError("down")
            refresh = asyncio.create_task(client.refresh_tools())
            await asyncio.sleep(0.02)
            assert client.registry.names == ("a_old", "b_keep")  # never empty mid-refresh
            await refresh
            assert client.registry.names == ("a_new", "b_keep")

    asyncio.run(main())


def test_calls_use_the_servers_own_tool_name_and_the_most_specific_timeout() -> None:
    async def main() -> list[tuple[str, Any, float | None]]:
        factory = FakeFactory({"a": ["search"], "b": ["search"]})
        servers = [_server("a", tool_timeout_secs=5.0), _server("b")]
        async with _client(servers, factory, tool_timeout_secs=30.0) as client:
            await client.call_tool("a_search", {"q": 1})
            await client.call_tool("b_search", {"q": 2})
            await client.call_tool("b_search", timeout_secs=1.5)
            with pytest.raises(McpToolNotFoundError):
                await client.call_tool("nope")
        return factory.latest("a").calls + factory.latest("b").calls

    assert asyncio.run(main()) == [
        ("search", {"q": 1}, 5.0),
        ("search", {"q": 2}, 30.0),
        ("search", {}, 1.5),
    ]


def test_server_and_global_concurrency_limits_hold() -> None:
    async def main() -> tuple[int, int]:
        factory = FakeFactory({"a": ["t"], "b": ["t"]}, call_delay=0.05)
        servers = [_server("a", max_concurrent_calls=1), _server("b")]
        async with _client(servers, factory, max_concurrent_calls=3) as client:
            await asyncio.gather(*(client.call_tool("a_t") for _ in range(4)))
            a_max = factory.latest("a").max_active
            await asyncio.gather(*(client.call_tool("b_t") for _ in range(8)))
            return a_max, factory.latest("b").max_active

    assert asyncio.run(main()) == (1, 3)


def test_a_saturated_server_does_not_starve_a_healthy_one() -> None:
    async def main() -> float:
        factory = FakeFactory({"a": ["t"], "b": ["t"]})
        factory.per_server["a"] = {"call_delay": 0.3}
        servers = [_server("a", max_concurrent_calls=1), _server("b")]
        async with _client(servers, factory, max_concurrent_calls=2) as client:
            slow = [asyncio.create_task(client.call_tool("a_t")) for _ in range(3)]
            await asyncio.sleep(0.02)
            started = time.perf_counter()
            await client.call_tool("b_t")
            elapsed = time.perf_counter() - started
            await asyncio.gather(*slow)
            return elapsed

    assert asyncio.run(main()) < 0.1


def test_a_dropped_connection_is_reestablished_by_the_next_call_with_backoff() -> None:
    async def main() -> tuple[int, bool, int]:
        now = [100.0]
        factory = FakeFactory({"a": ["t"]})
        client = McpClient(
            McpClientConfig(servers=(_server("a"),), reconnect_backoff_secs=2.0),
            connection_factory=factory,
            clock=lambda: now[0],
        )
        async with client:
            first = factory.latest("a")
            first.open = False
            factory.fail["a"] = McpTransportError("refused")
            with pytest.raises(McpTransportError):
                await client.call_tool("a_t")
            with pytest.raises(McpConnectionClosedError):  # inside the backoff window: no attempt
                await client.call_tool("a_t")
            assert len(factory.built.get("a", [])) == 1
            del factory.fail["a"]
            now[0] += 2.5
            await client.call_tool("a_t")
            second = factory.latest("a")
            return len(factory.built["a"]), first.closed, len(second.calls)

    assert asyncio.run(main()) == (2, True, 1)


def test_a_call_is_never_replayed_on_a_dead_connection() -> None:
    async def main() -> int:
        factory = FakeFactory({"a": ["t"]})
        async with _client([_server("a")], factory) as client:
            connection = factory.latest("a")

            async def dying(*_a: Any, **_k: Any):
                connection.open = False
                raise McpConnectionClosedError("gone mid-call")

            connection.call_tool = dying  # type: ignore[method-assign]
            with pytest.raises(McpConnectionClosedError):
                await client.call_tool("a_t")
            return len(factory.built["a"])

    assert asyncio.run(main()) == 1  # not reconnected, not retried


def test_list_changed_bursts_coalesce_into_one_more_refresh() -> None:
    async def main() -> tuple[int, tuple[str, ...]]:
        factory = FakeFactory({"a": ["one"]})
        async with _client([_server("a")], factory) as client:
            connection = factory.latest("a")
            listed = 0
            original = connection.list_tools

            async def counting():
                nonlocal listed
                listed += 1
                await asyncio.sleep(0.05)
                return await original()

            connection.list_tools = counting  # type: ignore[method-assign]
            factory.callbacks["a"]("a")
            await asyncio.sleep(0.02)  # the first refresh is now reading the server
            connection.names = ["one", "two"]
            for _ in range(4):
                factory.callbacks["a"]("a")
            await asyncio.sleep(0.3)
            return listed, client.registry.names

    listed, names = asyncio.run(main())
    assert listed == 2  # the running refresh, plus one for the burst that arrived during it
    assert names == ("a_one", "a_two")


def test_bindings_are_sorted_and_enforce_permission_and_report_tool_errors() -> None:
    async def main() -> None:
        factory = FakeFactory({"b": ["z", "a"]})
        async with _client([_server("b")], factory) as client:
            bindings = client.tool_bindings()
            assert list(bindings) == ["b_a", "b_z"]
            call = bindings["b_a"].call
            assert (await call("", None)).text == "ok"  # no arguments is {}
            assert factory.latest("b").calls[-1][1] == {}
            with pytest.raises(InvalidRequestError):
                await call("[1]", None)
            with pytest.raises(McpPermissionError):
                await call("{}", ToolCallContext(permission=ToolPermission.DENY))
            with pytest.raises(McpPermissionError):  # ask with nobody to ask fails closed
                await call("{}", ToolCallContext(permission=ToolPermission.ASK))

            async def yes(_request: Any) -> bool:
                return True

            approved = ToolCallContext(permission=ToolPermission.ASK, approver=yes)
            assert (await call("{}", approved)).is_error is False
            factory.latest("b").result = McpToolResult((McpTextContent("bad input"),), True)
            failed = await call("{}", None)
            assert (failed.is_error, failed.text) == (True, "bad input")

    asyncio.run(main())


def test_server_management_and_health() -> None:
    async def main() -> None:
        factory = FakeFactory({"a": ["t"], "b": ["u"]})
        async with _client([_server("a")], factory) as client:
            await client.add_server(_server("b"))
            with pytest.raises(McpError):
                await client.add_server(_server("b"))
            assert client.registry.names == ("a_t", "b_u")
            factory.latest("a").ping_error = McpTransportError("x")
            report = await client.ping_all()
            assert isinstance(report["a"], McpError)
            assert report["b"] is None
            await client.disconnect("b")
            assert not client.has_tool("b_u")
            assert not client.is_connected("b")
            with pytest.raises(McpError):
                await client.disconnect("b")
            await client.reconnect("b")
            assert client.has_tool("b_u")
            await client.remove_server("b")
            assert [s.server_id for s in client.status()] == ["a"]
            assert client.config.servers[0].id == "a"

    asyncio.run(main())
