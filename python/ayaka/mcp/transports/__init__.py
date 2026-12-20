"""Byte channels to MCP servers: stdio process, Streamable HTTP, WebSocket.

Public names are resolved from their submodule on first access, so importing the package never
loads ``aiohttp``; only the HTTP and WebSocket transports need it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.mcp.transports.base import McpTransport
    from ayaka.mcp.transports.factory import build_transport
    from ayaka.mcp.transports.sse import SseEvent, SseParser, iter_sse

__all__ = ["McpTransport", "SseEvent", "SseParser", "build_transport", "iter_sse"]

_EXPORTS = {
    "base": ("McpTransport",),
    "factory": ("build_transport",),
    "sse": ("SseEvent", "SseParser", "iter_sse"),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
