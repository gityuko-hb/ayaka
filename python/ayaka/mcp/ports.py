"""What the client needs from one connection, as a protocol.

:class:`~ayaka.mcp.client.McpClient` depends on this protocol and on a factory that builds one,
so a test or an in-process server can supply its own connection without a byte transport.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from ayaka.mcp.config import McpServerConfig
    from ayaka.mcp.types import McpResource, McpResourceContents, McpToolInfo, McpToolResult

__all__ = ["ConnectionFactory", "McpServerConnection", "ToolsChangedCallback"]

#: Called with the server id when a server says its tool list changed. Must not block.
type ToolsChangedCallback = Callable[[str], None]


class McpServerConnection(Protocol):
    """One live, initialized connection to one MCP server."""

    @property
    def server_id(self) -> str:
        """The configured id."""
        ...

    @property
    def server_name(self) -> str:
        """The configured display name."""
        ...

    @property
    def is_open(self) -> bool:
        """False once the transport has ended; the client then reconnects before the next call."""
        ...

    async def list_tools(self) -> tuple[McpToolInfo, ...]:
        """All tools, across pages."""
        ...

    async def call_tool(
        self, name: str, arguments: Mapping[str, Any], *, timeout_secs: float | None = None
    ) -> McpToolResult:
        """Run a tool by the server's own name."""
        ...

    async def list_resources(self) -> tuple[McpResource, ...]:
        """All resources, across pages."""
        ...

    async def read_resource(self, uri: str) -> tuple[McpResourceContents, ...]:
        """Every part of a resource."""
        ...

    async def ping(self) -> None:
        """Round-trip a ``ping`` request."""
        ...

    async def close(self) -> None:
        """Close the connection; idempotent."""
        ...


#: Builds an initialized connection for a server and wires its list-changed callback.
type ConnectionFactory = Callable[
    [McpServerConfig, ToolsChangedCallback], Awaitable[McpServerConnection]
]
