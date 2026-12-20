"""Wire parsing, rendering, configuration, and lazy-import checks for the MCP client."""

from __future__ import annotations

import subprocess
import sys

import pytest

from ayaka.core.errors import CapabilityError, ConfigError
from ayaka.mcp.config import (
    McpClientConfig,
    McpHttpSource,
    McpProcessSource,
    McpServerConfig,
    McpWebSocketSource,
)
from ayaka.mcp.errors import McpProtocolError
from ayaka.mcp.transports.factory import build_transport
from ayaka.mcp.types import (
    McpImageContent,
    McpResourceLink,
    McpTextContent,
    McpUnknownContent,
    parse_init_result,
    parse_resource_contents,
    parse_resources,
    parse_tool_infos,
    parse_tool_result,
)

pytestmark = pytest.mark.unit


def test_is_error_and_mime_type_are_read_under_their_wire_names() -> None:
    result = parse_tool_result(
        {
            "isError": True,
            "content": [
                {"type": "text", "text": "boom"},
                {"type": "image", "data": "AAAA", "mimeType": "image/png"},
            ],
        }
    )
    assert result.is_error is True
    assert result.content == (McpTextContent("boom"), McpImageContent("AAAA", "image/png"))
    assert result.render() == "boom\n[Image: image/png]"


def test_unknown_and_new_content_types_do_not_fail_the_call() -> None:
    result = parse_tool_result(
        {
            "content": [
                {"type": "resource_link", "uri": "file:///a", "name": "a"},
                {"type": "hologram", "x": 1},
            ]
        }
    )
    assert isinstance(result.content[0], McpResourceLink)
    assert isinstance(result.content[1], McpUnknownContent)
    assert result.render() == "[Resource link: file:///a]\n[hologram content]"


def test_structured_content_is_shown_when_there_is_no_text() -> None:
    result = parse_tool_result({"content": [], "structuredContent": {"n": 1}})
    assert result.render() == '{"n":1}'


def test_render_truncates_and_says_how_much() -> None:
    result = parse_tool_result({"content": [{"type": "text", "text": "x" * 100}]})
    assert result.render(10) == "x" * 10 + "\n[... 90 characters truncated ...]"


def test_malformed_content_is_a_protocol_error() -> None:
    with pytest.raises(McpProtocolError):
        parse_tool_result({"content": [{"type": "text"}]})
    with pytest.raises(McpProtocolError):
        parse_tool_result([])


def test_tool_page_returns_the_next_cursor() -> None:
    page = {
        "tools": [{"name": "a", "inputSchema": {"type": "object"}, "title": "A"}],
        "nextCursor": "c2",
    }
    tools, cursor = parse_tool_infos(page, "s", "S")
    assert cursor == "c2"
    assert (tools[0].name, tools[0].server_id, tools[0].title, tools[0].description) == (
        "a", "s", "A", None,
    )  # fmt: skip


def test_resource_reading_keeps_every_part() -> None:
    parts = parse_resource_contents(
        {"contents": [{"uri": "u", "text": "t"}, {"uri": "u", "blob": "AA", "mimeType": "x/y"}]}
    )
    assert [p.text for p in parts] == ["t", None]
    assert parts[1].blob == "AA"
    resources, cursor = parse_resources({"resources": [{"uri": "u", "size": 3}]})
    assert (resources[0].name, resources[0].size, cursor) == ("u", 3, None)


def test_initialize_result_capabilities() -> None:
    init = parse_init_result(
        {
            "protocolVersion": "2025-06-18",
            "capabilities": {"tools": {"listChanged": True}, "resources": {}},
            "serverInfo": {"name": "n", "version": "1"},
        }
    )
    caps = init.capabilities
    assert (caps.tools, caps.tools_list_changed, caps.resources, caps.prompts) == (
        True, True, True, False,
    )  # fmt: skip


def test_server_id_and_prefix_are_deterministic_not_random() -> None:
    first = McpServerConfig(name="Web Search", source=McpHttpSource(url="https://x/mcp"))
    second = McpServerConfig(name="Web Search", source=McpHttpSource(url="https://x/mcp"))
    assert first.id == second.id == "web_search"
    assert first.tool_prefix == "web_search"
    plain = McpServerConfig(id="a", source=McpProcessSource(command="c"), prefix_tools=False)
    assert plain.tool_prefix is None


def test_bearer_token_never_appears_in_repr() -> None:
    config = McpServerConfig(
        id="a", source=McpHttpSource(url="https://x"), bearer_token="sekret-token"
    )
    assert "sekret" not in repr(config)
    headers = config.auth_headers({"authorization": "old", "X-Key": "k"})
    assert headers == {"X-Key": "k", "Authorization": "Bearer sekret-token"}


@pytest.mark.parametrize(
    "build",
    [
        lambda: McpHttpSource(url="ftp://x"),
        lambda: McpWebSocketSource(url="https://x"),
        lambda: McpHttpSource(url="https://x", headers={"A": "b\r\nInjected: 1"}),
        lambda: McpServerConfig(source=McpProcessSource(command="c")),
        lambda: McpServerConfig(
            id="a", tool_prefix="bad prefix", source=McpProcessSource(command="c")
        ),
        lambda: McpClientConfig(
            servers=(
                McpServerConfig(id="a", source=McpProcessSource(command="c")),
                McpServerConfig(id="a", source=McpProcessSource(command="d")),
            )
        ),
    ],
)
def test_invalid_configuration_is_refused(build) -> None:
    with pytest.raises(ConfigError):
        build()


def test_from_mapping_builds_server_sources_and_defaults() -> None:
    config = McpClientConfig.from_mapping(
        {
            "servers": [
                {
                    "id": "fs",
                    "name": "Filesystem",
                    "source": {
                        "type": "Process",
                        "command": "mcp-fs",
                        "args": ["--root", "/srv/data"],
                    },
                    "tool_prefix": "fs",
                    "resources": ["file://**"],
                },
                {
                    "name": "Hugging Face",
                    "source": {"type": "Http", "url": "https://hf.co/mcp", "timeout_secs": 5},
                    "bearer_token": "t",
                },
            ],
            "tool_timeout_secs": 12,
            "max_concurrent_calls": None,
        }
    )
    assert [s.id for s in config.servers] == ["fs", "hugging_face"]
    assert config.servers[0].source == McpProcessSource(
        command="mcp-fs", args=("--root", "/srv/data")
    )
    assert config.tool_timeout_secs == 12.0
    assert config.max_concurrent_calls == 10


def test_importing_mcp_package_does_not_load_aiohttp_or_torch() -> None:
    code = (
        "import sys, ayaka, ayaka.mcp, ayaka.mcp.transports; "
        "assert 'aiohttp' not in sys.modules; "
        "assert 'torch' not in sys.modules"
    )
    result = subprocess.run(  # noqa: S603  # fixed interpreter and literal probe
        [sys.executable, "-c", code], check=False, capture_output=True
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")


def test_http_and_ws_transport_remedy_names_serve_extra_when_aiohttp_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    real_import = importlib.import_module

    def block_aiohttp(name: str, package: str | None = None):
        if name == "aiohttp":
            raise ModuleNotFoundError("No module named 'aiohttp'")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", block_aiohttp)
    http_cfg = McpServerConfig(id="h", source=McpHttpSource(url="http://127.0.0.1:8000/mcp"))
    with pytest.raises(CapabilityError) as http_err:
        build_transport(http_cfg, max_message_bytes=1024)
    assert http_err.value.capability == "mcp_http"
    assert http_err.value.remedy == "uv sync --extra serve"

    ws_cfg = McpServerConfig(id="w", source=McpWebSocketSource(url="ws://127.0.0.1:8000/ws"))
    with pytest.raises(CapabilityError) as ws_err:
        build_transport(ws_cfg, max_message_bytes=1024)
    assert ws_err.value.capability == "mcp_websocket"
    assert ws_err.value.remedy == "uv sync --extra serve"


def test_config_rejects_crlf_bearer_token_and_non_finite_timeouts() -> None:
    from ayaka.core.errors import ConfigError

    with pytest.raises(ConfigError):
        McpServerConfig(
            id="bad",
            source=McpHttpSource(url="https://example.com/mcp"),
            bearer_token="tok\r\nX-Injected: 1",
        )
    with pytest.raises(ConfigError):
        McpHttpSource(url="https://example.com/mcp", timeout_secs=float("inf"))
    raw_headers = {"X-Test": "1"}
    src = McpHttpSource(url="https://example.com/mcp", headers=raw_headers)
    raw_headers["X-Evil"] = "bad\r\n"
    assert "X-Evil" not in src.headers
