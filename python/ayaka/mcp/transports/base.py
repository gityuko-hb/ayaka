"""The seam between a byte channel and the JSON-RPC session.

A transport only moves whole JSON-RPC messages: :meth:`McpTransport.send` writes one, and every
message that arrives—response, notification, or server request—goes to the receiver the session
installed with :meth:`McpTransport.bind`. Matching responses to requests by id belongs to
:mod:`ayaka.mcp.jsonrpc`, so concurrent requests can overlap freely on one connection.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

__all__ = ["McpTransport"]

type Receiver = Callable[[Any], None]
type ClosedCallback = Callable[[BaseException | None], None]


class McpTransport(ABC):
    """One bidirectional JSON-RPC message channel to one MCP server."""

    #: True when the answer to a request travels in the response of the ``send`` that carried it
    #: (HTTP). The session then knows that a finished ``send`` without an answer is a failure.
    inline_responses: ClassVar[bool] = False

    def __init__(self) -> None:
        self._receiver: Receiver | None = None
        self._on_closed: ClosedCallback | None = None
        self.protocol_version: str | None = None

    def bind(self, receiver: Receiver, on_closed: ClosedCallback) -> None:
        """Install the session's callbacks; call before :meth:`start`.

        ``receiver`` must not block. ``on_closed`` is called once when the channel ends, with the
        reason, or ``None`` for an orderly close.
        """
        self._receiver = receiver
        self._on_closed = on_closed

    def _deliver(self, message: Any) -> None:
        if self._receiver is not None:
            self._receiver(message)

    def _closed(self, reason: BaseException | None) -> None:
        callback, self._on_closed = self._on_closed, None
        if callback is not None:
            callback(reason)

    @abstractmethod
    async def start(self) -> None:
        """Open the channel (spawn the process, connect the socket, create the HTTP session)."""

    @abstractmethod
    async def send(self, message: Mapping[str, Any]) -> None:
        """Write one JSON-RPC message.

        Raises:
            McpTransportError: The message could not be written.
            McpConnectionClosedError: The channel is gone.
        """

    @abstractmethod
    async def close(self) -> None:
        """Close the channel. Idempotent; never raises for a channel that is already gone."""

    def set_protocol_version(self, version: str) -> None:
        """Record the negotiated revision (HTTP sends it as a header on later requests)."""
        self.protocol_version = version
