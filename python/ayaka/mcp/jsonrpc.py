"""JSON-RPC 2.0 session over an :class:`~ayaka.mcp.transports.base.McpTransport`.

One :class:`JsonRpcSession` owns the table of in-flight requests of one connection. Requests
overlap freely: each gets an integer id and a future, and the transport's single reader hands every
incoming message to :meth:`JsonRpcSession.deliver`, which completes the future with that id.

The session also:

* answers server-to-client ``ping`` and rejects other server requests with ``-32601``, so a
  server that waits for an answer does not stall;
* forwards notifications (such as ``notifications/tools/list_changed``) to a callback;
* sends ``notifications/cancelled`` when a request times out or its caller is cancelled, so the
  server can stop work nobody will read;
* fails every pending request at once when the transport closes, instead of leaving them hanging.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
from typing import TYPE_CHECKING, Any, Final, cast

from ayaka.mcp.errors import (
    McpConnectionClosedError,
    McpError,
    McpProtocolError,
    McpServerError,
    McpTimeoutError,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from ayaka.mcp.transports.base import McpTransport

__all__ = ["JSONRPC_VERSION", "JsonRpcSession"]

JSONRPC_VERSION: Final = "2.0"
_METHOD_NOT_FOUND: Final = -32601
_BEST_EFFORT_TIMEOUT_SECS: Final = 5.0
_LOGGER = logging.getLogger(__name__)

type NotificationHandler = Callable[[str, Mapping[str, Any]], None]


class JsonRpcSession:
    """Request/response correlation for one connection.

    Args:
        transport: The channel. The session binds itself to it; call :meth:`start`.
        default_timeout: Seconds a request may wait when the call gives none.
        on_notification: Called with ``(method, params)`` for each server notification. Must not
            block.
    """

    def __init__(
        self,
        transport: McpTransport,
        *,
        default_timeout: float,
        on_notification: NotificationHandler | None = None,
    ) -> None:
        self._transport = transport
        self._default_timeout = default_timeout
        self._on_notification = on_notification
        self._ids = itertools.count(1)
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._closed_reason: BaseException | None = None
        self._closed = False
        transport.bind(self.deliver, self._transport_closed)

    @property
    def is_closed(self) -> bool:
        """Whether the transport has ended; no request can succeed any more."""
        return self._closed

    @property
    def pending_count(self) -> int:
        """Requests sent and not yet answered."""
        return len(self._pending)

    async def start(self) -> None:
        """Open the transport."""
        await self._transport.start()

    async def close(self) -> None:
        """Close the transport and fail what is still pending."""
        await self._transport.close()
        self._fail_all(McpConnectionClosedError("connection closed"))
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    # --- outgoing ---------------------------------------------------------------------------

    async def notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        """Send a notification (no id, no answer)."""
        self._raise_if_closed()
        message: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "method": method}
        if params:
            message["params"] = params
        await self._transport.send(message)

    async def request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_secs: float | None = None,
        cancellable: bool = True,
    ) -> Any:
        """Send a request and wait for its result.

        Args:
            method: The MCP method.
            params: Its parameters; ``None`` is sent as ``{}``.
            timeout_secs: Seconds to wait; the session default when ``None``.
            cancellable: Send ``notifications/cancelled`` on timeout or cancellation. Must be
                ``False`` for ``initialize``, which the specification forbids cancelling.

        Raises:
            McpTimeoutError: No answer in time.
            McpServerError: The server answered with an error object.
            McpTransportError: The channel failed.
        """
        self._raise_if_closed()
        request_id = next(self._ids)
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        message = {
            "jsonrpc": JSONRPC_VERSION,
            "id": request_id,
            "method": method,
            "params": dict(params) if params else {},
        }
        limit = self._default_timeout if timeout_secs is None else timeout_secs
        try:
            async with asyncio.timeout(limit):
                await self._transport.send(message)
                if self._transport.inline_responses and not future.done():
                    raise McpProtocolError(f"{method}: the response ended without an answer")
                return await future
        except TimeoutError:
            self._cancel_remote(request_id, "timeout", cancellable)
            raise McpTimeoutError(f"{method} timed out after {limit:g}s") from None
        except asyncio.CancelledError:
            self._cancel_remote(request_id, "cancelled", cancellable)
            raise
        finally:
            self._pending.pop(request_id, None)

    def _cancel_remote(self, request_id: int, reason: str, cancellable: bool) -> None:
        if not cancellable or self._closed:
            return
        params = {"requestId": request_id, "reason": reason}
        self._spawn(self.notify("notifications/cancelled", params))

    def _spawn(self, coroutine: Any) -> None:
        task: asyncio.Task[None] = asyncio.ensure_future(self._best_effort(coroutine))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    @staticmethod
    async def _best_effort(coroutine: Any) -> None:
        try:
            async with asyncio.timeout(_BEST_EFFORT_TIMEOUT_SECS):
                await coroutine
        except (McpError, TimeoutError) as error:
            _LOGGER.debug("best-effort message failed: %s", error)
        except Exception:
            _LOGGER.warning("unexpected error in best-effort message", exc_info=True)

    # --- incoming ---------------------------------------------------------------------------

    def deliver(self, message: Any) -> None:
        """Route one incoming JSON value; called by the transport's reader, never blocks."""
        if isinstance(message, list):  # a JSON-RPC batch, as 2025-03-26 servers may send
            for item in cast("list[Any]", message):
                if isinstance(item, dict):
                    self._deliver_one(cast("dict[str, Any]", item))
            return
        if not isinstance(message, dict):
            return
        self._deliver_one(cast("dict[str, Any]", message))

    def _deliver_one(self, body: dict[str, Any]) -> None:
        method = body.get("method")
        message_id = body.get("id")
        if isinstance(method, str):
            raw_params = body.get("params")
            params = cast("dict[str, Any]", raw_params) if isinstance(raw_params, dict) else {}
            if message_id is None:
                self._handle_notification(method, params)
            else:
                self._spawn(self._answer_server_request(message_id, method))
            return
        self._complete(message_id, body)

    def _handle_notification(self, method: str, params: Mapping[str, Any]) -> None:
        if self._on_notification is None:
            return
        try:
            self._on_notification(method, params)
        except Exception:
            _LOGGER.exception("notification handler failed for %s", method)

    def _complete(self, message_id: object, message: Mapping[str, Any]) -> None:
        if isinstance(message_id, bool):
            _LOGGER.debug("dropping an answer with boolean id: id=%r", message_id)
            return
        if isinstance(message_id, str) and message_id.isdigit():
            message_id = int(message_id)
        future = self._pending.get(message_id) if isinstance(message_id, int) else None
        if future is None or future.done():
            _LOGGER.debug("dropping an answer with no waiting request: id=%r", message_id)
            return
        error = message.get("error")
        if error is not None:
            detail = (
                cast("dict[str, Any]", error)
                if isinstance(error, dict)
                else {"message": str(error)}
            )
            future.set_exception(
                McpServerError(
                    f"MCP server error: {detail.get('message', detail)}",
                    context={"rpc_code": detail.get("code"), "data": detail.get("data")},
                )
            )
        elif "result" in message:
            future.set_result(message["result"])
        else:
            future.set_exception(McpProtocolError("answer has neither result nor error"))

    async def _answer_server_request(self, message_id: object, method: str) -> None:
        if method == "ping":
            reply: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "id": message_id, "result": {}}
        else:
            reply = {
                "jsonrpc": JSONRPC_VERSION,
                "id": message_id,
                "error": {"code": _METHOD_NOT_FOUND, "message": f"method not found: {method}"},
            }
        await self._transport.send(reply)

    # --- failure ----------------------------------------------------------------------------

    def _transport_closed(self, reason: BaseException | None) -> None:
        self._closed = True
        self._closed_reason = reason
        self._fail_all(self._closed_error())

    def _closed_error(self) -> McpConnectionClosedError:
        """What a request on a dead connection raises: always "closed", with the cause attached."""
        reason = self._closed_reason
        if isinstance(reason, McpConnectionClosedError):
            return reason
        error = McpConnectionClosedError(f"connection closed: {reason}" if reason else "closed")
        error.__cause__ = reason
        return error

    def _fail_all(self, error: McpError) -> None:
        self._closed = True
        for future in list(self._pending.values()):
            if not future.done():
                future.set_exception(error)
        self._pending.clear()

    def _raise_if_closed(self) -> None:
        if self._closed:
            raise self._closed_error()
