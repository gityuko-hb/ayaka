"""Tool registry (names, order, collisions, schema) and the SSE parser."""

from __future__ import annotations

import asyncio

import pytest

from ayaka.mcp.config import McpHttpSource, McpServerConfig
from ayaka.mcp.registry import (
    MAX_TOOL_NAME_CHARS,
    ToolRegistry,
    exposed_tool_name,
    is_strict_compatible,
    normalize_input_schema,
)
from ayaka.mcp.transports.sse import SseParser, iter_sse
from ayaka.mcp.types import McpToolInfo

pytestmark = pytest.mark.unit


def _server(server_id: str, **kwargs) -> McpServerConfig:
    return McpServerConfig(id=server_id, source=McpHttpSource(url="https://x"), **kwargs)


def _tool(server: str, name: str, schema=None, description: str = "d") -> McpToolInfo:
    return McpToolInfo(name, description, schema or {}, server, server)


def test_names_are_prefixed_sanitized_and_bounded() -> None:
    assert exposed_tool_name("web", "search") == "web_search"
    assert exposed_tool_name("web", "a.b c") == "web_a_b_c"
    long = exposed_tool_name("web", "x" * 200)
    assert len(long) == MAX_TOOL_NAME_CHARS
    assert long == exposed_tool_name("web", "x" * 200)  # reproducible, not random
    assert long != exposed_tool_name("web", "x" * 201)


def test_registry_order_does_not_depend_on_discovery_order() -> None:
    a, b = _server("a"), _server("b")
    tools_a = [_tool("a", "zeta"), _tool("a", "alpha")]
    tools_b = [_tool("b", "mid")]
    first = ToolRegistry.build([(a, tools_a), (b, tools_b)])
    second = ToolRegistry.build([(b, tools_b), (a, list(reversed(tools_a)))])
    assert first.names == second.names == ("a_alpha", "a_zeta", "b_mid")
    assert first.fingerprint == second.fingerprint


def test_fingerprint_follows_what_the_model_sees() -> None:
    server = _server("a")
    base = ToolRegistry.build([(server, [_tool("a", "t", description="one")])])
    same = ToolRegistry.build([(server, [_tool("a", "t", description="one")])])
    changed = ToolRegistry.build([(server, [_tool("a", "t", description="two")])])
    assert base.fingerprint == same.fingerprint != changed.fingerprint


def test_first_server_wins_a_collision_and_the_loser_is_reported() -> None:
    a = _server("a", prefix_tools=False)
    b = _server("b", prefix_tools=False)
    registry = ToolRegistry.build([(a, [_tool("a", "search")]), (b, [_tool("b", "search")])])
    assert registry.get("search").info.server_id == "a"  # type: ignore[union-attr]
    (conflict,) = registry.conflicts
    assert (conflict.kept_server_id, conflict.dropped_server_id) == ("a", "b")


def test_the_whole_schema_is_kept_not_just_properties() -> None:
    schema = {"properties": {"q": {"type": "string"}}, "required": ["q"]}
    normalized = normalize_input_schema(schema)
    assert normalized["required"] == ["q"]
    assert normalized["type"] == "object"
    assert normalize_input_schema({}) == {"type": "object", "properties": {}}
    registry = ToolRegistry.build([(_server("a"), [_tool("a", "t", schema)])])
    tool = registry.get("a_t")
    assert tool is not None
    assert tool.schema.parameters["required"] == ["q"]
    assert tool.strict is True


def test_strict_is_refused_for_external_refs_and_non_objects() -> None:
    assert is_strict_compatible({"type": "object", "properties": {"a": {"$ref": "#/$defs/x"}}})
    assert not is_strict_compatible({"type": "object", "properties": {"a": {"$ref": "http://x/y"}}})
    assert not is_strict_compatible({"type": "array"})


def test_sse_joins_data_lines_and_follows_the_event_stream_rules() -> None:
    parser = SseParser()
    lines = ["\ufeff: comment", "id: 7", "event: message", "data: {", "data:  1}", ""]
    events = [e for line in lines if (e := parser.feed(line)) is not None]
    assert len(events) == 1
    assert events[0].data == "{\n 1}"  # one leading space is dropped, the second is kept
    assert (events[0].id, parser.last_event_id) == ("7", "7")


def test_sse_iter_handles_crlf_and_flushes_an_unterminated_event() -> None:
    async def lines():
        for raw in (b"data: a\r\n", b"\r\n", b"data: b\r\n"):
            yield raw

    async def collect() -> list[str]:
        return [event.data async for event in iter_sse(lines())]

    assert asyncio.run(collect()) == ["a", "b"]


def test_sse_last_event_id_updates_only_on_dispatch_and_enforces_size_limit() -> None:
    parser = SseParser(max_event_bytes=10)
    assert parser.feed("id: 1") is None
    assert parser.feed("data: hi") is None
    # Not yet dispatched -> last_event_id must still be None
    assert parser.last_event_id is None
    event = parser.feed("")
    assert event is not None
    assert event.id == "1"
    assert parser.last_event_id == "1"

    # Unfinished event id does not overwrite last_event_id if dropped before blank line
    parser.feed("id: 2")
    parser.feed("data: ok")
    assert parser.last_event_id == "1"

    # Exceeding max_event_bytes raises ValueError
    with pytest.raises(ValueError, match="exceeds 10 bytes"):
        parser.feed("data: 0123456789")
