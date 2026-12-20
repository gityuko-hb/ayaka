"""Streamable HTTP transport for Ayaka's local MCP server (mounted at ``/mcp``).

Requires ``aiohttp`` from the ``serve`` extra. Never imported unless HTTP MCP is started.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import TYPE_CHECKING, Any, cast

from aiohttp import web

from ayaka.entrypoints.mcp.policy import is_loopback_address
from ayaka.entrypoints.mcp.protocol import PARSE_ERROR, jsonrpc_error
from ayaka.mcp.errors import McpPermissionError

if TYPE_CHECKING:
    from collections.abc import Callable

    from ayaka.entrypoints.mcp.server import McpServer

__all__ = ["McpHttpBridge", "serve_mcp_http"]


def _extract_method(value: object) -> str | None:
    if not isinstance(value, dict):
        return None
    method = cast("dict[str, Any]", value).get("method")
    return method if isinstance(method, str) else None


class McpHttpBridge:
    """Bridges aiohttp ``POST`` / ``GET`` / ``DELETE`` on ``/mcp`` to :class:`McpServer`."""

    def __init__(self, server: McpServer, *, max_body_bytes: int = 32 * 1024 * 1024) -> None:
        self._server = server
        self._max_body_bytes = max_body_bytes
        self._sessions: set[str] = set()

    def _check_access(self, request: web.Request) -> tuple[bool, web.Response | None]:
        remote_is_loopback = is_loopback_address(request.remote)
        try:
            self._server.policy.authorize_http_request(
                request.headers, remote_is_loopback=remote_is_loopback
            )
        except McpPermissionError as exc:
            status = exc.context.get("http_status")
            code = status if isinstance(status, int) else 403
            return remote_is_loopback, web.json_response(
                {"error": {"code": exc.code, "message": exc.message}}, status=code
            )
        return remote_is_loopback, None

    async def handle_post(self, request: web.Request) -> web.StreamResponse:
        """Handle a JSON-RPC request or notification sent to ``POST /mcp``."""
        remote_is_loopback, denied = self._check_access(request)
        if denied is not None:
            return denied
        raw = await request.read()
        if len(raw) > self._max_body_bytes:
            return web.json_response(
                {"error": {"code": "payload_too_large", "message": "MCP request body too large"}},
                status=413,
            )
        try:
            decoded: object = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            return web.json_response(
                jsonrpc_error(None, PARSE_ERROR, f"invalid JSON: {exc}"), status=400
            )

        method = _extract_method(decoded)
        session_id = request.headers.get("Mcp-Session-Id")
        if method != "initialize" and session_id is not None and session_id not in self._sessions:
            return web.Response(status=404, text="unknown or expired MCP session")

        reply = await self._server.handle_message(
            decoded, headers=request.headers, remote_is_loopback=remote_is_loopback
        )
        if reply is None:
            return web.Response(status=202)
        headers: dict[str, str] = {}
        if method == "initialize" and "result" in reply:
            new_id = uuid.uuid4().hex
            self._sessions.add(new_id)
            headers["Mcp-Session-Id"] = new_id
            version = reply["result"].get("protocolVersion")
            if isinstance(version, str):
                headers["MCP-Protocol-Version"] = version
        elif session_id is not None:
            headers["Mcp-Session-Id"] = session_id
        return web.json_response(reply, headers=headers)

    async def handle_get(self, request: web.Request) -> web.Response:
        """Server-push SSE streams are not offered; return 405 after auth checks."""
        _, denied = self._check_access(request)
        if denied is not None:
            return denied
        return web.Response(status=405, text="server-initiated SSE stream is not offered")

    async def handle_delete(self, request: web.Request) -> web.Response:
        """Terminate an active MCP session."""
        _, denied = self._check_access(request)
        if denied is not None:
            return denied
        session_id = request.headers.get("Mcp-Session-Id")
        if session_id is not None:
            self._sessions.discard(session_id)
        return web.Response(status=204)

    def mount(self, app: web.Application, *, path: str = "/mcp") -> None:
        """Register ``POST``, ``GET``, and ``DELETE`` routes on ``app``."""
        app.router.add_post(path, self.handle_post)
        app.router.add_get(path, self.handle_get)
        app.router.add_delete(path, self.handle_delete)


async def serve_mcp_http(
    server: McpServer,
    *,
    host: str = "127.0.0.1",
    port: int = 8001,
    stop: asyncio.Event | None = None,
    on_ready: Callable[[str, int], None] | None = None,
) -> None:
    """Run a standalone Streamable HTTP MCP server until ``stop`` is set."""
    stop_event = stop if stop is not None else asyncio.Event()
    app = web.Application()
    McpHttpBridge(server).mount(app)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        site = web.TCPSite(runner, host, port)
        await site.start()
        bound_host, bound_port = runner.addresses[0][:2]
        if on_ready is not None:
            on_ready(str(bound_host), int(bound_port))
        await stop_event.wait()
    finally:
        await runner.cleanup()
