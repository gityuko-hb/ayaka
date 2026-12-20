"""Test doubles for the MCP client: an in-memory transport, a scripted server, a fake connection."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from ayaka.mcp.errors import McpConnectionClosedError, McpTransportError
from ayaka.mcp.transports.base import McpTransport
from ayaka.mcp.types import McpTextContent, McpToolInfo, McpToolResult

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ayaka.mcp.config import McpServerConfig
    from ayaka.mcp.ports import ToolsChangedCallback

Handler = "Callable[[ScriptedTransport, Mapping[str, Any]], Awaitable[None]]"


class ScriptedTransport(McpTransport):
    """Loopback transport: every sent message goes to ``handler``, which may ``push`` replies."""

    def __init__(self, handler: Any = None, *, inline: bool = False) -> None:
        super().__init__()
        self.handler = handler
        self.sent: list[dict[str, Any]] = []
        self.started = False
        self.closed = False
        self.inline_responses = inline  # type: ignore[misc]  # a test toggles the class flag

    async def start(self) -> None:
        self.started = True

    async def send(self, message: Mapping[str, Any]) -> None:
        if self.closed:
            raise McpConnectionClosedError("closed")
        self.sent.append(dict(message))
        if self.handler is not None:
            await self.handler(self, message)

    async def close(self) -> None:
        self.closed = True
        self._closed(None)

    def push(self, message: Any) -> None:
        self._deliver(message)

    def drop(self, reason: BaseException | None = None) -> None:
        self._closed(reason or McpTransportError("dropped"))

    def methods(self) -> list[str]:
        return [str(m.get("method")) for m in self.sent if "method" in m]


def reply(transport: ScriptedTransport, message: Mapping[str, Any], result: Any) -> None:
    transport.push({"jsonrpc": "2.0", "id": message["id"], "result": result})


class FakeServer:
    """A standard MCP server behaviour for :class:`ScriptedTransport`."""

    def __init__(
        self,
        *,
        tools: Sequence[Mapping[str, Any]] = (),
        page_size: int | None = None,
        capabilities: Mapping[str, Any] | None = None,
        version: str = "2025-06-18",
        resources: Sequence[Mapping[str, Any]] = (),
        repeat_cursor: bool = False,
    ) -> None:
        self.tools = list(tools)
        self.page_size = page_size
        self.capabilities = (
            dict(capabilities) if capabilities is not None else {"tools": {"listChanged": True}}
        )
        self.version = version
        self.resources = list(resources)
        self.repeat_cursor = repeat_cursor
        self.init_params: Mapping[str, Any] | None = None

    async def __call__(self, transport: ScriptedTransport, message: Mapping[str, Any]) -> None:
        method = message.get("method")
        if "id" not in message:
            return
        params: Mapping[str, Any] = message.get("params") or {}
        if method == "initialize":
            self.init_params = params
            reply(
                transport,
                message,
                {
                    "protocolVersion": self.version,
                    "capabilities": self.capabilities,
                    "serverInfo": {"name": "fake", "version": "1"},
                },
            )
        elif method == "tools/list":
            reply(transport, message, self._page(self.tools, "tools", params.get("cursor")))
        elif method == "resources/list":
            reply(transport, message, self._page(self.resources, "resources", params.get("cursor")))
        elif method == "resources/read":
            uri = params["uri"]
            contents = [
                {"uri": uri, "text": "one"},
                {"uri": uri, "blob": "AAAA", "mimeType": "application/octet-stream"},
            ]
            reply(transport, message, {"contents": contents})
        elif method == "tools/call":
            text = f"{params['name']}:{params.get('arguments')}"
            reply(transport, message, {"content": [{"type": "text", "text": text}]})
        elif method == "ping":
            reply(transport, message, {})

    def _page(self, items: list[Any], key: str, cursor: Any) -> dict[str, Any]:
        if self.repeat_cursor:
            return {key: items[:1], "nextCursor": "same"}
        size = self.page_size or max(len(items), 1)
        start = int(cursor) if cursor else 0
        end = start + size
        page: dict[str, Any] = {key: items[start:end]}
        if end < len(items):
            page["nextCursor"] = str(end)
        return page


def tool_dict(name: str, *, description: str = "d", properties: Mapping[str, Any] | None = None):
    schema = {"type": "object", "properties": dict(properties or {"q": {"type": "string"}})}
    return {"name": name, "description": description, "inputSchema": schema}


class FakeConnection:
    """A connection for client tests: scripted tools, latency, failure switches."""

    def __init__(
        self,
        config: McpServerConfig,
        tools: Sequence[str] = (),
        *,
        connect_delay: float = 0.0,
        call_delay: float = 0.0,
    ) -> None:
        self.config = config
        self.names = list(tools)
        self.connect_delay = connect_delay
        self.call_delay = call_delay
        self.open = True
        self.closed = False
        self.calls: list[tuple[str, Mapping[str, Any], float | None]] = []
        self.active = 0
        self.max_active = 0
        self.result: McpToolResult = McpToolResult((McpTextContent("ok"),))
        self.list_error: Exception | None = None
        self.ping_error: Exception | None = None

    @property
    def server_id(self) -> str:
        return self.config.id

    @property
    def server_name(self) -> str:
        return self.config.name or self.config.id

    @property
    def is_open(self) -> bool:
        return self.open

    async def list_tools(self) -> tuple[McpToolInfo, ...]:
        if self.list_error is not None:
            raise self.list_error
        return tuple(
            McpToolInfo(
                n,
                f"{n} tool",
                {"type": "object", "properties": {}},
                self.server_id,
                self.server_name,
            )
            for n in self.names
        )

    async def call_tool(
        self, name: str, arguments: Mapping[str, Any], *, timeout_secs: float | None = None
    ):
        self.calls.append((name, arguments, timeout_secs))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(self.call_delay)
            return self.result
        finally:
            self.active -= 1

    async def list_resources(self):
        return ()

    async def read_resource(self, uri: str):
        return ()

    async def ping(self) -> None:
        if self.ping_error is not None:
            raise self.ping_error

    async def close(self) -> None:
        self.closed = True
        self.open = False


class FakeFactory:
    """A connection factory over ``FakeConnection``\\ s; remembers every one it built."""

    def __init__(self, tools: Mapping[str, Sequence[str]], **options: Any) -> None:
        self.tools = dict(tools)
        self.options = options
        self.built: dict[str, list[FakeConnection]] = {}
        self.fail: dict[str, Exception] = {}
        self.callbacks: dict[str, ToolsChangedCallback] = {}
        self.per_server: dict[str, dict[str, Any]] = {}

    def latest(self, server_id: str) -> FakeConnection:
        return self.built[server_id][-1]

    async def __call__(self, config: McpServerConfig, on_tools_changed: ToolsChangedCallback):
        options = {**self.options, **self.per_server.get(config.id, {})}
        connection = FakeConnection(config, self.tools.get(config.id, ()), **options)
        if connection.connect_delay:
            await asyncio.sleep(connection.connect_delay)
        if config.id in self.fail:
            raise self.fail[config.id]
        self.callbacks[config.id] = on_tools_changed
        self.built.setdefault(config.id, []).append(connection)
        return connection
