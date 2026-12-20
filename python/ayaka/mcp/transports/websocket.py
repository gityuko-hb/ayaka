"""WebSocket transport: one JSON-RPC message per text frame.

A single reader task feeds the JSON-RPC session so overlapping requests can complete out of order.
Handshake time is bounded by ``timeout_secs``, keep-alive uses aiohttp's ping/pong heartbeat, and
the maximum frame size follows ``max_message_bytes``.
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

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ayaka.mcp.config import McpWebSocketSource

__all__ = ["WebSocketTransport"]

_LOGGER = logging.getLogger(__name__)
_HEARTBEAT_SECS: Final = 30.0
_DEFAULT_CONNECT_SECS: Final = 30.0


class WebSocketTransport(McpTransport):
    """A WebSocket connection to an MCP server."""

    def __init__(
        self, source: McpWebSocketSource, *, headers: Mapping[str, str], max_message_bytes: int
    ) -> None:
        super().__init__()
        self._source = source
        self._headers = dict(headers)
        self._limit = max_message_bytes
        self._http: aiohttp.ClientSession | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._reader: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._closing = False

    async def start(self) -> None:
        http = aiohttp.ClientSession()
        try:
            async with asyncio.timeout(self._source.timeout_secs or _DEFAULT_CONNECT_SECS):
                self._ws = await http.ws_connect(
                    self._source.url,
                    headers=self._headers,
                    heartbeat=_HEARTBEAT_SECS,
                    max_msg_size=self._limit,
                )
        except BaseException as error:
            await http.close()
            if isinstance(error, (aiohttp.ClientError, TimeoutError)):
                raise McpTransportError(f"WebSocket connection failed: {error!r}") from error
            raise
        self._http = http
        self._reader = asyncio.create_task(self._read(self._ws))

    async def _read(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        reason: BaseException | None = None
        try:
            while True:
                frame = await ws.receive()
                if frame.type in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                    try:
                        message = json.loads(frame.data)
                    except ValueError:
                        _LOGGER.debug("non-JSON WebSocket frame ignored")
                        continue
                    if isinstance(message, dict | list):
                        self._deliver(message)
                elif frame.type == aiohttp.WSMsgType.ERROR:
                    reason = McpTransportError(f"WebSocket error: {ws.exception()!r}")
                    break
                elif frame.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                    aiohttp.WSMsgType.CLOSED,
                ):
                    break
            if not self._closing and reason is None:
                reason = McpConnectionClosedError(
                    f"WebSocket closed by the server ({ws.close_code})"
                )
        except asyncio.CancelledError:
            raise
        except Exception as error:  # the reader must always report the end
            reason = McpProtocolError(f"WebSocket reader failed: {error!r}")
        finally:
            self._closed(None if self._closing else reason)

    async def send(self, message: Mapping[str, Any]) -> None:
        ws = self._ws
        if ws is None or ws.closed or self._closing:
            raise McpConnectionClosedError("WebSocket is not open")
        text = json.dumps(message, separators=(",", ":"), ensure_ascii=False)
        async with self._write_lock:
            try:
                await ws.send_str(text)
            except (aiohttp.ClientError, ConnectionResetError) as error:
                raise McpConnectionClosedError("WebSocket send failed") from error

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._ws is not None:
            with contextlib.suppress(aiohttp.ClientError, ConnectionResetError, TimeoutError):
                async with asyncio.timeout(5.0):
                    await self._ws.close()
        if self._reader is not None:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
        if self._http is not None:
            await self._http.close()
        self._closed(None)
