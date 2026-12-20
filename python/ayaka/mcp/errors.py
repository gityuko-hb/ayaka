"""Errors raised by the MCP client.

Every class derives from :class:`~ayaka.core.errors.AyakaError`, so the serving layer maps them
once. The split follows what a caller can do about it:

* :class:`McpTransportError` — the bytes did not get through; retryable.
  :class:`McpConnectionClosedError` is the subclass that says the connection is gone for good
  (a process exited, a socket closed, an HTTP session expired) and a reconnect is needed.
* :class:`McpTimeoutError` — a request got no answer in time; the client already told the server
  to cancel it.
* :class:`McpProtocolError` — the server answered, but not in MCP.
* :class:`McpServerError` — the server answered with a JSON-RPC error object.

A tool that runs and reports ``isError`` is *not* an exception: that result is data for the
model (see :class:`~ayaka.mcp.types.McpToolResult`).
"""

from __future__ import annotations

from ayaka.core.errors import AyakaError

__all__ = [
    "McpConnectionClosedError",
    "McpError",
    "McpPermissionError",
    "McpProtocolError",
    "McpServerError",
    "McpTimeoutError",
    "McpToolNotFoundError",
    "McpTransportError",
]


class McpError(AyakaError, RuntimeError):
    """Base class for MCP client failures."""

    code = "mcp_error"


class McpTransportError(McpError):
    """The transport failed to send or receive a message."""

    code = "mcp_transport_error"
    retryable = True


class McpConnectionClosedError(McpTransportError):
    """The connection is gone; only a new connection can carry further requests."""

    code = "mcp_connection_closed"


class McpTimeoutError(McpError):
    """A request was not answered within its deadline."""

    code = "mcp_timeout"
    retryable = True


class McpProtocolError(McpError):
    """The peer sent a message that is not valid MCP / JSON-RPC 2.0."""

    code = "mcp_protocol_error"


class McpServerError(McpError):
    """The server answered a request with a JSON-RPC ``error`` object.

    ``context`` carries ``rpc_code`` (the JSON-RPC integer) and ``data`` (the optional payload).
    """

    code = "mcp_server_error"

    @property
    def rpc_code(self) -> int | None:
        """The JSON-RPC error code, when the server sent an integer."""
        value = self.context.get("rpc_code")
        return value if isinstance(value, int) else None


class McpToolNotFoundError(McpError):
    """No registered tool has the requested name."""

    code = "mcp_tool_not_found"


class McpPermissionError(McpError):
    """The call was refused by the permission policy, before anything was sent."""

    code = "mcp_permission_denied"
