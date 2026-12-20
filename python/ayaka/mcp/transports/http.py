"""Streamable HTTP transport: JSON-RPC in POST bodies, answers as JSON or an event stream.

Implements the MCP Streamable HTTP specification:

* Every message of an SSE response stream is delivered to the session, so progress notifications
  and server requests preceding the response are handled cleanly.
* ``Mcp-Session-Id`` (from ``initialize``) and ``MCP-Protocol-Version`` are sent on subsequent
  requests; ``close`` terminates the session with HTTP ``DELETE``.
* HTTP ``404`` on a live session marks the connection closed so the client can reconnect cleanly.
* HTTP ``202`` / ``204`` answers to notifications succeed without a body.
* After ``notifications/initialized``, a background ``GET`` opens the optional server-to-client
  SSE stream with ``Last-Event-ID`` resume; servers that do not offer one are left alone.
* Per-request deadlines are owned by :class:`~ayaka.mcp.jsonrpc.JsonRpcSession`, not by a fixed
  HTTP read timeout, so long-running tool calls are bounded by ``tool_timeout_secs``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import TYPE_CHECKING, Any, Final

import aiohttp

from ayaka.mcp.errors import McpConnectionClosedError, McpProtocolError, McpTransportError
from ayaka.mcp.transports.base import McpTransport
from ayaka.mcp.transports.sse import SseParser

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ayaka.mcp.config import McpHttpSource

__all__ = ["HttpTransport"]

_LOGGER = logging.getLogger(__name__)
_ACCEPT: Final = "application/json, text/event-stream"
_CONNECT_SECS: Final = 30.0
_LISTEN_BACKOFF: Final = (1.0, 2.0, 5.0, 10.0, 30.0)


class HttpTransport(McpTransport):
    """An MCP server behind one HTTP endpoint."""

    inline_responses = True

    def __init__(
        self, source: McpHttpSource, *, headers: Mapping[str, str], max_message_bytes: int
    ) -> None:
        super().__init__()
        self._url = source.url
        self._connect_secs = source.timeout_secs or _CONNECT_SECS
        self._headers = dict(headers)
        self._limit = max_message_bytes
        self._http: aiohttp.ClientSession | None = None
        self._session_id: str | None = None
        self._listener: asyncio.Task[None] | None = None
        self._closing = False

    async def start(self) -> None:
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=self._connect_secs)
        self._http = aiohttp.ClientSession(
            timeout=timeout, read_bufsize=max(2**16, self._limit // 2)
        )

    def _request_headers(self, *, accept: str = _ACCEPT) -> dict[str, str]:
        headers = {**self._headers, "Accept": accept}
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        if self.protocol_version:
            headers["MCP-Protocol-Version"] = self.protocol_version
        return headers

    async def send(self, message: Mapping[str, Any]) -> None:
        http = self._http
        if http is None or http.closed or self._closing:
            raise McpConnectionClosedError("HTTP transport is closed")
        headers = {**self._request_headers(), "Content-Type": "application/json"}
        try:
            async with http.post(self._url, data=_dump(message), headers=headers) as response:
                await self._handle(response, message)
        except aiohttp.ClientError as error:
            raise McpTransportError(f"HTTP request failed: {error!r}") from error
        if message.get("method") == "notifications/initialized" and self._listener is None:
            self._listener = asyncio.create_task(self._listen(http))

    async def _handle(self, response: aiohttp.ClientResponse, message: Mapping[str, Any]) -> None:
        if message.get("method") == "initialize":
            self._session_id = response.headers.get("Mcp-Session-Id") or self._session_id
        status = response.status
        if status in (202, 204):
            return
        if status == 404 and self._session_id:
            self._session_id = None
            error = McpConnectionClosedError("MCP session expired (HTTP 404)")
            self._closed(error)
            raise error
        if status >= 400:
            body = (await response.content.read(512)).decode("utf-8", errors="replace")
            raise McpTransportError(f"HTTP {status} from the MCP server: {body.strip()[:300]}")
        if "text/event-stream" in response.headers.get("Content-Type", "").lower():
            parser = SseParser(max_event_bytes=self._limit)
            try:
                async for raw in response.content:
                    event = parser.feed(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
                    if event is not None:
                        self._deliver_data(event.data)
            except ValueError as error:
                raise McpProtocolError(f"SSE response exceeds {self._limit} bytes") from error
            tail = parser.flush()
            if tail is not None:
                self._deliver_data(tail.data)
            return
        body_buf = bytearray()
        async for chunk in response.content.iter_chunked(65536):
            body_buf.extend(chunk)
            if len(body_buf) > self._limit:
                raise McpProtocolError(f"response exceeds {self._limit} bytes")
        if body_buf.strip():
            self._deliver_data(body_buf.decode("utf-8", errors="replace"))

    def _deliver_data(self, data: str) -> None:
        if not data.strip():
            return
        try:
            message = json.loads(data)
        except ValueError as error:
            raise McpProtocolError(f"the server sent invalid JSON: {data[:120]!r}") from error
        if isinstance(message, dict | list):
            self._deliver(message)

    async def _listen(self, http: aiohttp.ClientSession) -> None:
        """Hold the optional GET stream open; reconnect with ``Last-Event-ID`` after a drop."""
        last_event_id: str | None = None
        attempt = 0
        while not self._closing and not http.closed:
            headers = self._request_headers(accept="text/event-stream")
            if last_event_id:
                headers["Last-Event-ID"] = last_event_id
            parser = SseParser(max_event_bytes=self._limit, last_event_id=last_event_id)
            try:
                async with http.get(self._url, headers=headers) as response:
                    status = response.status
                    kind = response.headers.get("Content-Type", "").lower()
                    if status == 405 or (status == 200 and "text/event-stream" not in kind):
                        _LOGGER.debug("no server stream offered (HTTP %s)", status)
                        return
                    if status == 404 and self._session_id:
                        self._session_id = None
                        self._closed(McpConnectionClosedError("MCP session expired (HTTP 404)"))
                        return
                    if status != 200:
                        _LOGGER.debug("server stream unavailable (HTTP %s); will retry", status)
                    else:
                        attempt = 0
                        async for raw in response.content:
                            event = parser.feed(
                                raw.decode("utf-8", errors="replace").rstrip("\r\n")
                            )
                            if event is not None:
                                last_event_id = parser.last_event_id
                                with contextlib.suppress(McpProtocolError):
                                    self._deliver_data(event.data)
            except (aiohttp.ClientError, TimeoutError, ValueError) as error:
                _LOGGER.debug("server stream dropped: %r", error)
            await asyncio.sleep(_LISTEN_BACKOFF[min(attempt, len(_LISTEN_BACKOFF) - 1)])
            attempt += 1

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._listener is not None:
            self._listener.cancel()
            await asyncio.gather(self._listener, return_exceptions=True)
        http = self._http
        if http is not None and not http.closed:
            if self._session_id:
                with contextlib.suppress(aiohttp.ClientError, TimeoutError):
                    async with (
                        asyncio.timeout(5.0),
                        http.delete(self._url, headers=self._request_headers()),
                    ):
                        pass
            await http.close()
        self._closed(None)


def _dump(message: Mapping[str, Any]) -> bytes:
    return json.dumps(message, separators=(",", ":"), ensure_ascii=False).encode()
