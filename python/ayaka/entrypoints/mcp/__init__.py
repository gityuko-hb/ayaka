"""Built-in opt-in local Model Context Protocol (MCP) server for Ayaka.

Exposes six local operational tools (``bench``, ``connect``, ``doctor``, ``plan``, ``status``,
``stop``) over stdio (``ayaka mcp``) or loopback Streamable HTTP (``ayaka serve --mcp`` or
``ayaka mcp --transport http``), with explicit read/write access separation and fail-closed
authentication checks.

Public names are resolved lazily from their defining submodules; importing this package loads
neither ``aiohttp`` nor ``torch``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.entrypoints.mcp.http import McpHttpBridge, serve_mcp_http
    from ayaka.entrypoints.mcp.policy import McpAccessPolicy, ToolAccessLevel, is_loopback_address
    from ayaka.entrypoints.mcp.protocol import McpToolDefinition, McpToolOutcome
    from ayaka.entrypoints.mcp.server import McpServer
    from ayaka.entrypoints.mcp.stdio import run_stdio_server
    from ayaka.entrypoints.mcp.tools import McpServerContext, build_default_tools

__all__ = [
    "McpAccessPolicy",
    "McpHttpBridge",
    "McpServer",
    "McpServerContext",
    "McpToolDefinition",
    "McpToolOutcome",
    "ToolAccessLevel",
    "build_default_tools",
    "is_loopback_address",
    "run_stdio_server",
    "serve_mcp_http",
]

_EXPORTS = {
    "http": ("McpHttpBridge", "serve_mcp_http"),
    "policy": ("McpAccessPolicy", "ToolAccessLevel", "is_loopback_address"),
    "protocol": ("McpToolDefinition", "McpToolOutcome"),
    "server": ("McpServer",),
    "stdio": ("run_stdio_server",),
    "tools": ("McpServerContext", "build_default_tools"),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
