"""Finding a marker in generated tokens when the tokenizer does not have it as one token.

``</think>`` is one id for most reasoning models. For the others it is spelled with ordinary
tokens, and the model may spell it differently from ``encode("</think>")``: the last piece often
comes out merged with the text after it (``">\\n\\n"``). Comparing ids alone misses that, while the
output parser, which reads text, does not. This module matches the way the parser does: a one-token
marker by its id, a spelled marker by its text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = ["SpelledMarker"]


@dataclass(frozen=True, slots=True)
class SpelledMarker:
    """A marker as token ids, and as text when it is not one token.

    Attributes:
        ids: The ids ``encode`` gives for the marker.
        text: Its bytes when it is spelled and the vocabulary is known; empty to match ids only.
        token_text: The bytes of a token id; required with ``text``.
    """

    ids: tuple[int, ...]
    text: bytes = b""
    token_text: Callable[[int], bytes] | None = None

    @classmethod
    def of(
        cls, ids: tuple[int, ...], token_text: Callable[[int], bytes] | None = None
    ) -> SpelledMarker:
        """The marker ``ids``, matched by text when it is spelled and ``token_text`` is given."""
        if token_text is None or len(ids) < 2:
            return cls(ids)
        return cls(ids, b"".join(token_text(token) for token in ids), token_text)

    @property
    def window(self) -> int:
        """How many recent tokens :meth:`ends` needs."""
        return max(len(self.ids), len(self.text))

    def ends(self, tokens: Sequence[int]) -> bool:
        """Whether the marker is complete in ``tokens``, the most recent ones."""
        if self.ids and tuple(tokens[-len(self.ids) :]) == self.ids:
            return True
        if not self.text or self.token_text is None:
            return False
        return self.text in b"".join(self.token_text(token) for token in tokens)
