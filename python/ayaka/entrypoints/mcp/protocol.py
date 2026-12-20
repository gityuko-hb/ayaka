"""Protocol records and JSON-RPC 2.0 helpers for Ayaka's local MCP server."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from ayaka.mcp.jsonrpc import JSONRPC_VERSION
from ayaka.mcp.types import PROTOCOL_VERSION_LATEST, SUPPORTED_PROTOCOL_VERSIONS

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from ayaka.entrypoints.mcp.policy import ToolAccessLevel

__all__ = [
    "INTERNAL_ERROR",
    "INVALID_PARAMS",
    "INVALID_REQUEST",
    "METHOD_NOT_FOUND",
    "PARSE_ERROR",
    "PERMISSION_DENIED",
    "McpToolDefinition",
    "McpToolOutcome",
    "jsonrpc_error",
    "jsonrpc_result",
    "negotiate_protocol_version",
]

PARSE_ERROR: Final = -32700
INVALID_REQUEST: Final = -32600
METHOD_NOT_FOUND: Final = -32601
INVALID_PARAMS: Final = -32602
INTERNAL_ERROR: Final = -32603
PERMISSION_DENIED: Final = -32001

type ToolAccessResolver = Callable[[Mapping[str, Any]], ToolAccessLevel]
type ToolHandler = Callable[[Mapping[str, Any]], Awaitable[McpToolOutcome]]


@dataclass(frozen=True, slots=True)
class McpToolOutcome:
    """Result returned by a local MCP tool handler.

    Attributes:
        data: Structured JSON-serializable payload emitted in ``structuredContent`` and rendered as
            text when ``text`` is omitted.
        is_error: Sets ``isError`` in the MCP ``tools/call`` result (operational failure returned
            to the model/caller rather than a protocol error).
        text: Optional human-readable text block; defaults to compact indented JSON of ``data``.
    """

    data: Mapping[str, Any]
    is_error: bool = False
    text: str | None = None

    def as_wire(self) -> dict[str, Any]:
        """Serialize into the MCP ``tools/call`` result object."""
        rendered = (
            self.text
            if self.text is not None
            else json.dumps(self.data, indent=2, ensure_ascii=False)
        )
        return {
            "content": [{"type": "text", "text": rendered}],
            "structuredContent": dict(self.data),
            "isError": self.is_error,
        }


@dataclass(frozen=True, slots=True)
class McpToolDefinition:
    """Metadata, schema, access tier, and async handler for one local MCP tool."""

    name: str
    description: str
    input_schema: Mapping[str, Any]
    access_level: ToolAccessLevel | ToolAccessResolver
    handler: ToolHandler = field(repr=False)

    def resolve_access(self, arguments: Mapping[str, Any]) -> ToolAccessLevel:
        """Compute the access tier for this call's arguments."""
        if callable(self.access_level):
            return self.access_level(arguments)
        return self.access_level

    def as_wire(self) -> dict[str, Any]:
        """Serialize into an MCP ``tools/list`` entry."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": dict(self.input_schema),
        }


def negotiate_protocol_version(requested: object) -> str:
    """Pick the MCP protocol revision to reply with during ``initialize``."""
    if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS:
        return requested
    return PROTOCOL_VERSION_LATEST


def jsonrpc_result(request_id: object, result: Any) -> dict[str, Any]:
    """Build a JSON-RPC 2.0 success response object."""
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}


def jsonrpc_error(
    request_id: object, code: int, message: str, *, data: Any = None
) -> dict[str, Any]:
    """Build a JSON-RPC 2.0 error response object."""
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "error": error}
