"""Transport-neutral JSON-RPC 2.0 MCP server dispatcher."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

from ayaka.__version__ import __version__
from ayaka.entrypoints.mcp.protocol import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PERMISSION_DENIED,
    jsonrpc_error,
    jsonrpc_result,
    negotiate_protocol_version,
)
from ayaka.mcp.errors import McpPermissionError
from ayaka.mcp.jsonrpc import JSONRPC_VERSION

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from ayaka.entrypoints.mcp.policy import McpAccessPolicy
    from ayaka.entrypoints.mcp.protocol import McpToolDefinition

__all__ = ["McpServer"]

_LOGGER = logging.getLogger("ayaka.mcp.server")


class McpServer:
    """Handles MCP JSON-RPC 2.0 messages for a fixed set of local tools.

    Tools are stored in deterministic name-sorted order so ``tools/list`` returns a stable listing
    across runs.
    """

    def __init__(
        self,
        tools: Iterable[McpToolDefinition],
        *,
        policy: McpAccessPolicy,
        instructions: str | None = None,
    ) -> None:
        ordered = tuple(sorted(tools, key=lambda tool: tool.name))
        self._ordered = ordered
        self._tools: dict[str, McpToolDefinition] = {tool.name: tool for tool in ordered}
        self._policy = policy
        self._instructions = instructions

    @property
    def policy(self) -> McpAccessPolicy:
        """The access policy enforced by this server."""
        return self._policy

    @property
    def tool_names(self) -> tuple[str, ...]:
        """Exposed tool names in deterministic sorted order."""
        return tuple(tool.name for tool in self._ordered)

    async def handle_message(
        self,
        raw: object,
        *,
        headers: Mapping[str, str] | None = None,
        remote_is_loopback: bool = True,
    ) -> dict[str, Any] | None:
        """Process one JSON-RPC message; returns a reply dict or ``None`` for notifications."""
        if not isinstance(raw, dict):
            return jsonrpc_error(None, INVALID_REQUEST, "request must be a JSON object")
        body = cast("dict[str, Any]", raw)
        request_id = body.get("id")
        is_notification = "id" not in body
        if body.get("jsonrpc") != JSONRPC_VERSION:
            if is_notification:
                return None
            return jsonrpc_error(request_id, INVALID_REQUEST, "jsonrpc must be '2.0'")
        method = body.get("method")
        if not isinstance(method, str) or not method:
            if is_notification:
                return None
            return jsonrpc_error(request_id, INVALID_REQUEST, "method must be a non-empty string")
        raw_params = body.get("params")
        if raw_params is None:
            params: Mapping[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = cast("dict[str, Any]", raw_params)
        else:
            if is_notification:
                return None
            return jsonrpc_error(request_id, INVALID_PARAMS, "params must be a JSON object")
        if is_notification:
            _LOGGER.debug("MCP notification received: %s", method)
            return None
        return await self._dispatch(
            request_id, method, params, headers=headers, remote_is_loopback=remote_is_loopback
        )

    async def _dispatch(
        self,
        request_id: object,
        method: str,
        params: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None,
        remote_is_loopback: bool,
    ) -> dict[str, Any]:
        if method == "initialize":
            version = negotiate_protocol_version(params.get("protocolVersion"))
            result: dict[str, Any] = {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "ayaka", "version": __version__},
            }
            if self._instructions:
                result["instructions"] = self._instructions
            return jsonrpc_result(request_id, result)
        if method == "ping":
            return jsonrpc_result(request_id, {})
        if method == "tools/list":
            return jsonrpc_result(request_id, {"tools": [t.as_wire() for t in self._ordered]})
        if method == "tools/call":
            return await self._call_tool(
                request_id, params, headers=headers, remote_is_loopback=remote_is_loopback
            )
        return jsonrpc_error(request_id, METHOD_NOT_FOUND, f"method not found: {method}")

    async def _call_tool(
        self,
        request_id: object,
        params: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None,
        remote_is_loopback: bool,
    ) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name:
            return jsonrpc_error(request_id, INVALID_PARAMS, "tools/call requires string 'name'")
        raw_args = params.get("arguments", {})
        if not isinstance(raw_args, dict):
            return jsonrpc_error(
                request_id, INVALID_PARAMS, "tools/call 'arguments' must be a JSON object"
            )
        arguments = cast("dict[str, Any]", raw_args)
        tool = self._tools.get(name)
        if tool is None:
            return jsonrpc_error(request_id, INVALID_PARAMS, f"unknown tool: {name}")
        level = tool.resolve_access(arguments)
        try:
            self._policy.authorize_tool(
                name, level, headers=headers, remote_is_loopback=remote_is_loopback
            )
        except McpPermissionError as exc:
            return jsonrpc_error(
                request_id,
                PERMISSION_DENIED,
                exc.message,
                data={"reason": exc.context.get("reason", "permission_denied")},
            )
        try:
            outcome = await tool.handler(arguments)
            wire = outcome.as_wire()
        except Exception:
            _LOGGER.exception("MCP tool %r failed unexpectedly", name)
            return jsonrpc_error(request_id, INTERNAL_ERROR, f"tool {name!r} failed unexpectedly")
        return jsonrpc_result(request_id, wire)
