"""Model Context Protocol client: connect to MCP servers and run their tools.

``McpClient`` connects to servers over stdio, Streamable HTTP or WebSocket, keeps one immutable,
deterministically ordered registry of their tools, and runs calls with timeouts, bounded
concurrency and reconnection. ``McpClient.tool_bindings`` gives an agent loop the tools as
schemas plus async callables. Public names are resolved from their submodule on first access;
importing the package loads neither ``aiohttp`` nor a transport.

HTTP and WebSocket servers need the ``serve`` extra (``uv sync --extra serve``); stdio needs only
the Python standard library.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.mcp.client import McpClient, McpServerState, McpServerStatus
    from ayaka.mcp.config import (
        McpClientConfig,
        McpHttpSource,
        McpProcessSource,
        McpServerConfig,
        McpServerSource,
        McpWebSocketSource,
    )
    from ayaka.mcp.connection import McpConnection, open_connection
    from ayaka.mcp.errors import (
        McpConnectionClosedError,
        McpError,
        McpPermissionError,
        McpProtocolError,
        McpServerError,
        McpTimeoutError,
        McpToolNotFoundError,
        McpTransportError,
    )
    from ayaka.mcp.ports import ConnectionFactory, McpServerConnection
    from ayaka.mcp.registry import RegisteredTool, ToolConflict, ToolRegistry
    from ayaka.mcp.tools import (
        ToolApprover,
        ToolBinding,
        ToolCallContext,
        ToolOutput,
        ToolPermission,
        ToolSource,
    )
    from ayaka.mcp.types import McpResource, McpToolInfo, McpToolResult

__all__ = [
    "ConnectionFactory",
    "McpClient",
    "McpClientConfig",
    "McpConnection",
    "McpConnectionClosedError",
    "McpError",
    "McpHttpSource",
    "McpPermissionError",
    "McpProcessSource",
    "McpProtocolError",
    "McpResource",
    "McpServerConfig",
    "McpServerConnection",
    "McpServerError",
    "McpServerSource",
    "McpServerState",
    "McpServerStatus",
    "McpTimeoutError",
    "McpToolInfo",
    "McpToolNotFoundError",
    "McpToolResult",
    "McpTransportError",
    "McpWebSocketSource",
    "RegisteredTool",
    "ToolApprover",
    "ToolBinding",
    "ToolCallContext",
    "ToolConflict",
    "ToolOutput",
    "ToolPermission",
    "ToolRegistry",
    "ToolSource",
    "open_connection",
]

_EXPORTS = {
    "client": ("McpClient", "McpServerState", "McpServerStatus"),
    "config": (
        "McpClientConfig",
        "McpHttpSource",
        "McpProcessSource",
        "McpServerConfig",
        "McpServerSource",
        "McpWebSocketSource",
    ),
    "connection": ("McpConnection", "open_connection"),
    "errors": (
        "McpConnectionClosedError",
        "McpError",
        "McpPermissionError",
        "McpProtocolError",
        "McpServerError",
        "McpTimeoutError",
        "McpToolNotFoundError",
        "McpTransportError",
    ),
    "ports": ("ConnectionFactory", "McpServerConnection"),
    "registry": ("RegisteredTool", "ToolConflict", "ToolRegistry"),
    "tools": (
        "ToolApprover",
        "ToolBinding",
        "ToolCallContext",
        "ToolOutput",
        "ToolPermission",
        "ToolSource",
    ),
    "types": ("McpResource", "McpToolInfo", "McpToolResult"),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
