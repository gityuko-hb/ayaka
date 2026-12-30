"""Reading output that is a sequence of messages, each inside special tokens.

Most models mark only what is not answer text: a reasoning block, a function call. Inkling 2 marks
everything. It writes messages one after the other, and each names what it holds::

    <|message_model|><|content_thinking|>...<|end_message|>
    <|message_model|><|content_text|>...<|end_message|>
    <|message_model|>get_weather<|content_invoke_tool_json|>{...}<|end_message|>
    <|content_model_end_sampling|>

So text means nothing until the token before it is known, and a plain answer has markers too. They
are special tokens, which the detokenizer drops by default: without them, the reasoning would run
into the answer. A request read by this parser therefore asks for them
(``SamplingParams.skip_special_tokens`` off), and the parser takes them out again.

:class:`MessageParser` has the interface of
:class:`~ayaka.entrypoints.parsers.reasoning.ReasoningParser`, whose place it takes. A function
call is passed on with its markers, which the JSON tool-call parser reads as in any other format.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

from ayaka.entrypoints.parsers.markers import MarkerScanner

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ayaka.entrypoints.parsers.markers import Marker

__all__ = ["MessageMarkers", "MessageParser"]


class _In(Enum):
    HEADER = auto()
    REASONING = auto()
    ANSWER = auto()
    CALL = auto()


@dataclass(frozen=True, slots=True)
class MessageMarkers:
    """The special tokens around the messages of one model.

    Attributes:
        message: Opens a message of the model; a name may follow.
        reasoning: Starts reasoning.
        answers: Each starts answer text.
        call: Starts a function call.
        end: Ends a message.
        stop: Ends the turn.
    """

    message: Marker
    reasoning: Marker
    answers: tuple[Marker, ...]
    call: Marker
    end: Marker
    stop: Marker

    @property
    def every(self) -> tuple[Marker, ...]:
        """All of them."""
        return (self.message, self.reasoning, *self.answers, self.call, self.end, self.stop)


class MessageParser:
    """Splits one request's messages into reasoning and answer text, and drops their markers.

    Args:
        markers: The model's markers.
        previous_content: Answer text the prompt already ends with; the output continues it.
    """

    framed = True

    def __init__(self, markers: MessageMarkers, *, previous_content: str = "") -> None:
        self._markers = markers
        self._scanner = MarkerScanner(markers.every)
        self._opens = {
            markers.reasoning: _In.REASONING,
            markers.call: _In.CALL,
            **dict.fromkeys(markers.answers, _In.ANSWER),
        }
        self._state = _In.ANSWER if previous_content else _In.HEADER
        self._token_state = self._state
        self._header: list[str] = []
        self._framed_output = bool(previous_content)
        self._answer_tokens: tuple[int, ...] = ()
        self._last_reasoning_tokens = 0

    @property
    def inside(self) -> bool:
        """Whether the output is inside reasoning now."""
        return self._state is _In.REASONING

    @property
    def answer_tokens(self) -> tuple[int, ...]:
        """The ids of the last noted fragment that are answer text or belong to a call."""
        return self._answer_tokens

    @property
    def last_reasoning_tokens(self) -> int:
        """Reasoning tokens in the last noted fragment, markers excluded."""
        return self._last_reasoning_tokens

    def note_tokens(self, token_ids: Iterable[int]) -> None:
        """Record the token ids of the next piece of text, before feeding the text."""
        ids = tuple(token_ids)
        self._scanner.note_tokens(ids)
        by_id = {marker.token_id: marker for marker in self._markers.every}
        answer: list[int] = []
        self._last_reasoning_tokens = 0
        for token in ids:
            marker = by_id.get(token)
            before = self._token_state
            self._token_state = self._after(before, marker)
            if _In.CALL in (before, self._token_state) or (marker is None and before is _In.ANSWER):
                answer.append(token)
            elif marker is None and before is _In.REASONING:
                self._last_reasoning_tokens += 1
        self._answer_tokens = tuple(answer)

    def feed(self, text: str) -> list[tuple[bool, str]]:
        """Take the next piece of text; return ``(is_reasoning, text)`` pieces.

        At most one of each, reasoning first: the tool-call parser spends the tokens of a fragment
        on one text, so the calls and the answer of a fragment have to reach it together.
        """
        pieces: list[tuple[bool, str]] = []
        while True:
            before, marker = self._scanner.scan(text, self._active())
            text = ""
            self._emit(before, pieces)
            if marker is None:
                break
            self._framed_output = True
            self._header.clear()
            state = self._after(self._state, marker)
            # The call parser needs the marker that opens a call and the one that closes it.
            if state is _In.CALL or (self._state is _In.CALL and marker == self._markers.end):
                pieces.append((False, marker.text))
            self._state = state
        joined = (
            (kind, "".join(part for reasoning, part in pieces if reasoning is kind))
            for kind in (True, False)
        )
        return [(kind, part) for kind, part in joined if part]

    def finish(self) -> list[tuple[bool, str]]:
        """Release everything held back at the end of the output."""
        pieces: list[tuple[bool, str]] = []
        self._emit(self._scanner.flush(), pieces)
        header = "".join(self._header)
        self._header.clear()
        if header and not self._framed_output:
            # Not one marker came: the output is not in this format, and is not lost either.
            pieces.append((False, header))
        return pieces

    def _active(self) -> tuple[Marker, ...]:
        """The markers that count now: inside a message, only those that leave it."""
        markers = self._markers
        if self._state is _In.HEADER:
            return markers.every
        return (markers.end, markers.message, markers.stop)

    def _after(self, state: _In, marker: Marker | None) -> _In:
        if marker is None:
            return state
        if state is _In.HEADER:
            return self._opens.get(marker, _In.HEADER)
        return _In.HEADER if marker not in self._opens else state

    def _emit(self, text: str, pieces: list[tuple[bool, str]]) -> None:
        if not text:
            return
        if self._state is _In.HEADER:
            self._header.append(text)
            return
        pieces.append((self._state is _In.REASONING, text))
