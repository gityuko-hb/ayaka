"""Server-Sent Events parsing, incremental and independent of any HTTP library.

Follows the WHATWG event-stream rules: an event ends at a blank line, multiple ``data`` lines are
joined by ``\\n``, at most one leading space after the colon is stripped, comment lines and unknown
fields are ignored. An event still open when the stream ends is flushed so servers that close right
after the final ``data:`` line still deliver their message.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import AsyncIterable, AsyncIterator

__all__ = ["SseEvent", "SseParser", "iter_sse"]


@dataclass(frozen=True, slots=True)
class SseEvent:
    """One dispatched event."""

    data: str
    event: str = "message"
    id: str | None = None


class SseParser:
    """Feed it lines (without their terminator); it returns an event when one completes."""

    __slots__ = (
        "_data",
        "_data_bytes",
        "_event",
        "_first",
        "_id",
        "_max_event_bytes",
        "last_event_id",
    )

    def __init__(
        self, *, max_event_bytes: int | None = None, last_event_id: str | None = None
    ) -> None:
        self._data: list[str] = []
        self._data_bytes = 0
        self._event = ""
        self._id: str | None = None
        self._first = True
        self._max_event_bytes = max_event_bytes
        #: The id of the last dispatched event that carried one; send as ``Last-Event-ID``.
        self.last_event_id: str | None = last_event_id

    def feed(self, line: str) -> SseEvent | None:
        """Process one line; return the event it completes, if any."""
        if self._first:
            self._first = False
            line = line.removeprefix("\ufeff")
        if not line:
            return self.flush()
        if line.startswith(":"):
            return None
        field, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        match field:
            case "data":
                if self._max_event_bytes is not None:
                    added = len(value.encode("utf-8")) + (1 if self._data else 0)
                    if self._data_bytes + added > self._max_event_bytes:
                        self._data, self._data_bytes, self._event, self._id = [], 0, "", None
                        raise ValueError(f"SSE event exceeds {self._max_event_bytes} bytes")
                    self._data_bytes += added
                self._data.append(value)
            case "event":
                self._event = value
            case "id" if "\0" not in value:
                self._id = value
            case _:
                pass
        return None

    def flush(self) -> SseEvent | None:
        """Dispatch the event being built, if it has data; reset for the next one."""
        data, event, event_id = self._data, self._event, self._id
        self._data, self._data_bytes, self._event, self._id = [], 0, "", None
        if not data:
            return None
        if event_id is not None:
            self.last_event_id = event_id
        return SseEvent("\n".join(data), event or "message", event_id)


async def iter_sse(lines: AsyncIterable[bytes]) -> AsyncIterator[SseEvent]:
    """Yield the events of a stream given as raw lines (as aiohttp's ``StreamReader`` iterates)."""
    parser = SseParser()
    async for raw in lines:
        event = parser.feed(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
        if event is not None:
            yield event
    tail = parser.flush()
    if tail is not None:
        yield tail
