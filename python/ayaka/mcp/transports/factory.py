"""Pick the transport for a server's source.

``aiohttp`` (the ``serve`` extra) is needed by the HTTP and WebSocket transports only; a
stdio-only setup runs on the Python standard library. The check happens here, with a message that
names the extra, and the transport modules are imported only after it passes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.mcp.config import McpHttpSource, McpProcessSource, McpWebSocketSource
from ayaka.utils.import_utils import require_module

if TYPE_CHECKING:
    from ayaka.mcp.config import McpServerConfig
    from ayaka.mcp.transports.base import McpTransport

__all__ = ["build_transport"]

_REMEDY = "uv sync --extra serve"


def build_transport(config: McpServerConfig, *, max_message_bytes: int) -> McpTransport:
    """Create (not start) the transport that reaches ``config.source``.

    Raises:
        CapabilityError: The source needs ``aiohttp`` and it is not installed.
    """
    source = config.source
    if isinstance(source, McpProcessSource):
        from ayaka.mcp.transports.process import ProcessTransport

        return ProcessTransport(source, max_message_bytes=max_message_bytes)
    headers = config.auth_headers(source.headers)
    if isinstance(source, McpHttpSource):
        require_module("aiohttp", capability="mcp_http", remedy=_REMEDY)
        from ayaka.mcp.transports.http import HttpTransport

        return HttpTransport(source, headers=headers, max_message_bytes=max_message_bytes)
    assert isinstance(source, McpWebSocketSource)  # noqa: S101  # the alias has three members
    require_module("aiohttp", capability="mcp_websocket", remedy=_REMEDY)
    from ayaka.mcp.transports.websocket import WebSocketTransport

    return WebSocketTransport(source, headers=headers, max_message_bytes=max_message_bytes)
