"""Linear-time Suffix Automaton (SAM) proposer for repetitive coding-agent speculative decoding.

Builds an exact O(N) suffix automaton over each request's prompt (repository files, tool
outputs) and committed output history. Unlike fixed-n-gram lookup tables, SAM finds the
**longest** suffix match anywhere in context in O(1) amortized time per committed token and
proposes up to ``min(max_k, int(alpha * match_len))`` continuation tokens (SAM-Decoding /
SuffixDecoding style).

Pure Python (imports no torch).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

from ayaka.speculative.proposer import EMPTY_PROPOSAL, Proposal
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from ayaka.configs.model import ModelConfig
    from ayaka.core.types import RequestId, TokenId

__all__ = ["SuffixAutomaton", "SuffixAutomatonProposer"]


def _empty_transitions() -> dict[int, int]:
    return {}


@dataclass(slots=True)
class _SamNode:
    length: int = 0
    link: int = -1
    endpos: int = -1
    transitions: dict[int, int] = field(default_factory=_empty_transitions)


class SuffixAutomaton:
    """Online O(N) suffix automaton tracking exact longest-suffix match and continuation."""

    def __init__(self, *, max_tokens: int = 131_072) -> None:
        self._max_tokens = require_int(max_tokens, "max_tokens", minimum=16)
        self._tokens: list[int] = []
        self._nodes: list[_SamNode] = [_SamNode()]
        self._last: int = 0
        # Live query cursor tracking the longest suffix of the current stream that appeared earlier
        self._cursor_state: int = 0
        self._cursor_len: int = 0

    def __len__(self) -> int:
        return len(self._tokens)

    @property
    def match_length(self) -> int:
        """Length of the longest suffix of committed tokens seen earlier in this automaton."""
        return self._cursor_len

    def extend(self, tokens: Sequence[int]) -> None:
        """Append ``tokens`` to the automaton and advance the live suffix-match cursor."""
        for tok in tokens:
            self._advance_cursor(int(tok))
            if len(self._tokens) < self._max_tokens:
                self._append_token(int(tok))

    def _advance_cursor(self, tok: int) -> None:
        state = self._cursor_state
        length = self._cursor_len
        while state != -1 and tok not in self._nodes[state].transitions:
            state = self._nodes[state].link
            length = self._nodes[state].length if state != -1 else 0
        if state == -1:
            self._cursor_state = 0
            self._cursor_len = 0
        else:
            self._cursor_state = self._nodes[state].transitions[tok]
            self._cursor_len = length + 1

    def _append_token(self, tok: int) -> None:
        pos = len(self._tokens)
        self._tokens.append(tok)
        cur = len(self._nodes)
        self._nodes.append(_SamNode(length=self._nodes[self._last].length + 1, endpos=pos))
        p = self._last
        while p != -1 and tok not in self._nodes[p].transitions:
            self._nodes[p].transitions[tok] = cur
            p = self._nodes[p].link
        if p == -1:
            self._nodes[cur].link = 0
        else:
            q = self._nodes[p].transitions[tok]
            if self._nodes[p].length + 1 == self._nodes[q].length:
                self._nodes[cur].link = q
            else:
                clone = len(self._nodes)
                q_node = self._nodes[q]
                self._nodes.append(
                    _SamNode(
                        length=self._nodes[p].length + 1,
                        link=q_node.link,
                        endpos=q_node.endpos,
                        transitions=dict(q_node.transitions),
                    )
                )
                while p != -1 and self._nodes[p].transitions.get(tok) == q:
                    self._nodes[p].transitions[tok] = clone
                    p = self._nodes[p].link
                self._nodes[q].link = clone
                self._nodes[cur].link = clone
        self._last = cur

    def continuation(self, max_k: int) -> tuple[tuple[int, ...], int]:
        """Return ``(draft_tokens, match_len)`` continuing from the latest matched occurrence."""
        if max_k <= 0 or self._cursor_len <= 0:
            return (), 0
        endpos = self._nodes[self._cursor_state].endpos
        if endpos < 0 or endpos + 1 >= len(self._tokens):
            return (), self._cursor_len
        start = endpos + 1
        stop = min(len(self._tokens), start + max_k)
        return tuple(self._tokens[start:stop]), self._cursor_len


class SuffixAutomatonProposer:
    """Coding-agent speculative proposer backed by per-request :class:`SuffixAutomaton`."""

    name: ClassVar[str] = "suffix"

    def __init__(
        self,
        *,
        min_match: int = 4,
        length_scale: float = 1.5,
        max_tokens_per_request: int = 131_072,
    ) -> None:
        self._min_match = require_int(min_match, "min_match", minimum=1)
        self._length_scale = float(length_scale)
        self._max_tokens = require_int(max_tokens_per_request, "max_tokens_per_request", minimum=16)
        self._automata: dict[RequestId, SuffixAutomaton] = {}
        self._banned: dict[RequestId, frozenset[int]] = {}
        self._allowed: dict[RequestId, frozenset[int] | None] = {}

    def supports(self, model_config: ModelConfig) -> str | None:
        """Model-free proposer: supports every dense, hybrid, and MoE architecture."""
        del model_config
        return None

    def on_admit(
        self,
        request_id: RequestId,
        prompt: Sequence[TokenId],
        *,
        prediction: Sequence[TokenId] = (),
        banned_tokens: Collection[TokenId] = (),
        allowed_tokens: Collection[TokenId] | None = None,
    ) -> None:
        sam = SuffixAutomaton(max_tokens=self._max_tokens)
        if prediction:
            sam.extend([int(t) for t in prediction])
        sam.extend([int(t) for t in prompt])
        self._automata[request_id] = sam
        self._banned[request_id] = frozenset(int(t) for t in banned_tokens)
        self._allowed[request_id] = (
            frozenset(int(t) for t in allowed_tokens) if allowed_tokens is not None else None
        )

    def propose(self, request_id: RequestId, max_k: int) -> Proposal:
        sam = self._automata.get(request_id)
        if sam is None or max_k <= 0:
            return EMPTY_PROPOSAL
        match_len = sam.match_length
        if match_len < self._min_match:
            return EMPTY_PROPOSAL
        budget = min(max_k, max(1, int(match_len * self._length_scale)))
        raw, conf = sam.continuation(budget)
        if not raw:
            return EMPTY_PROPOSAL
        banned = self._banned.get(request_id, frozenset())
        allowed = self._allowed.get(request_id)
        filtered: list[TokenId] = []
        for tok in raw:
            if tok in banned or (allowed is not None and tok not in allowed):
                break
            filtered.append(tok)
        if not filtered:
            return EMPTY_PROPOSAL
        return Proposal(tokens=tuple(filtered), confidence=conf, source=self.name)

    def on_commit(self, request_id: RequestId, tokens: Sequence[TokenId]) -> None:
        sam = self._automata.get(request_id)
        if sam is not None and tokens:
            sam.extend([int(t) for t in tokens])

    def release(self, request_id: RequestId) -> None:
        self._automata.pop(request_id, None)
        self._banned.pop(request_id, None)
        self._allowed.pop(request_id, None)
