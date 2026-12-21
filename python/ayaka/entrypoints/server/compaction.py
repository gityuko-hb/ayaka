"""Turn-safe context compaction for long-running multi-turn and tool-using sessions.

Compaction drops oldest turns in atomic units so that:

- ``system`` instructions and ``tools`` definitions stay byte-exact,
- an assistant ``tool_calls`` turn is never separated from its matching ``tool`` results
  (including parallel multi-tool calls),
- protocol-specific invariants hold after every cut (for Anthropic Messages, the first turn
  remains ``user`` and consecutive ``assistant`` turns are never introduced), and
- watermark chunking (``high_watermark`` -> ``target_watermark``) avoids re-compacting on
  every turn so the shared prompt prefix stays stable for KV cache reuse.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ayaka.core.errors import ContextLengthError
from ayaka.entrypoints.conversation import Conversation

if TYPE_CHECKING:
    from collections.abc import Callable

    from ayaka.entrypoints.conversation import Turn

__all__ = [
    "AtomicExchange",
    "CompactionConfig",
    "CompactionReport",
    "ProtocolKind",
    "compact_conversation",
    "group_exchanges",
    "verify_protocol_invariants",
]

type ProtocolKind = Literal["openai", "anthropic"]

_LOG = logging.getLogger("ayaka.serve")


@dataclass(frozen=True, slots=True)
class AtomicExchange:
    """An indivisible sequence of turns that must be kept or dropped together."""

    turns: tuple[Turn, ...]
    call_ids: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class CompactionConfig:
    """Watermark and retention bounds for :func:`compact_conversation`.

    When a conversation fits within ``high_watermark * max_prompt_tokens`` (and
    ``max_prompt_tokens``), compaction is a no-op so the prompt prefix stays untouched.
    Once it crosses ``high_watermark``, oldest exchanges are dropped until the prompt
    fits within ``target_watermark * max_prompt_tokens`` (falling back to
    ``max_prompt_tokens`` if preserving ``preserve_recent_exchanges`` exceeds the target).
    """

    high_watermark: float = 0.90
    target_watermark: float = 0.70
    preserve_recent_exchanges: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.high_watermark, bool) or isinstance(self.target_watermark, bool):
            raise ValueError("compaction watermarks must be floats, not booleans")
        if not (0.0 < self.target_watermark <= self.high_watermark <= 1.0):
            raise ValueError(
                "compaction watermarks must satisfy "
                "0 < target_watermark <= high_watermark <= 1.0, "
                f"got target={self.target_watermark}, high={self.high_watermark}"
            )
        if isinstance(self.preserve_recent_exchanges, bool) or self.preserve_recent_exchanges < 1:
            raise ValueError(
                f"preserve_recent_exchanges must be >= 1, got {self.preserve_recent_exchanges}"
            )


@dataclass(frozen=True, slots=True)
class CompactionReport:
    """Structured summary emitted by :func:`compact_conversation`."""

    dropped_exchanges: int
    dropped_turns: int
    before_tokens: int
    after_tokens: int
    protocol: ProtocolKind = "openai"

    @property
    def compacted(self) -> bool:
        """Whether at least one turn was dropped."""
        return self.dropped_turns > 0


def _group_tool_units(turns: tuple[Turn, ...]) -> list[AtomicExchange]:
    """First pass: bind every assistant tool-call turn to all of its matching tool turns."""
    units: list[AtomicExchange] = []
    index = 0
    total = len(turns)
    while index < total:
        current = turns[index]
        if current.role == "assistant" and current.tool_calls:
            call_ids = {call.id for call in current.tool_calls if call.id}
            end = index + 1
            while end < total and turns[end].role == "tool":
                end += 1
            # Transitive closure: if any later tool turn references an open call_id, extend
            # the span, sweep inner assistant call_ids into ``call_ids``, and repeat until fixed.
            while call_ids:
                last_ref = end - 1
                for scan in range(end, total):
                    if turns[scan].role == "tool" and turns[scan].tool_call_id in call_ids:
                        last_ref = scan
                if last_ref < end:
                    break
                prev_end = end
                end = last_ref + 1
                while end < total and turns[end].role == "tool":
                    end += 1
                grew = False
                for inner in turns[prev_end:end]:
                    if inner.role == "assistant" and inner.tool_calls:
                        for call in inner.tool_calls:
                            if call.id and call.id not in call_ids:
                                call_ids.add(call.id)
                                grew = True
                if not grew:
                    break
            units.append(AtomicExchange(turns=turns[index:end], call_ids=frozenset(call_ids)))
            index = end
        elif current.role == "tool" and units:
            # Attach stray tool result to the preceding unit rather than leaving an orphan start.
            prev = units[-1]
            merged_ids = set(prev.call_ids)
            if current.tool_call_id:
                merged_ids.add(current.tool_call_id)
            units[-1] = AtomicExchange(
                turns=(*prev.turns, current),
                call_ids=frozenset(merged_ids),
            )
            index += 1
        else:
            units.append(AtomicExchange(turns=(current,)))
            index += 1
    return units


def group_exchanges(
    turns: tuple[Turn, ...],
    *,
    require_user_start: bool = False,
) -> list[AtomicExchange]:
    """Partition ``turns`` into indivisible :class:`AtomicExchange` units.

    Args:
        turns: Conversation turns (excluding ``system``).
        require_user_start: When ``True`` (e.g. Anthropic Messages), merge non-``user``
            units (``assistant`` turns and multi-round tool loops) into the preceding
            ``user``-anchored exchange so every valid compaction cut leaves the remaining
            history starting with a ``user`` turn and preserves role alternation.
    """
    units = _group_tool_units(turns)
    if not require_user_start or not units:
        return units

    exchanges: list[AtomicExchange] = []
    for unit in units:
        starts_with_user = unit.turns[0].role == "user"
        if not exchanges or starts_with_user:
            exchanges.append(unit)
        else:
            prev = exchanges[-1]
            exchanges[-1] = AtomicExchange(
                turns=(*prev.turns, *unit.turns),
                call_ids=prev.call_ids | unit.call_ids,
            )
    return exchanges


def verify_protocol_invariants(
    conversation: Conversation,
    *,
    protocol: ProtocolKind = "openai",
) -> list[str]:
    """Verify structural and protocol invariants on ``conversation``.

    Returns an empty list when all invariants hold; otherwise returns human-readable
    descriptions of every violation found.
    """
    errors: list[str] = []
    turns = conversation.turns
    if not turns:
        return ["conversation has no turns"]

    if turns[0].role == "tool":
        errors.append("conversation starts with an orphaned tool turn")

    if protocol == "anthropic" and turns[0].role != "user":
        errors.append(f"anthropic conversation must start with 'user', got {turns[0].role!r}")

    # Check tool_call <-> tool_result pairing across the entire turn sequence.
    pending_ids: list[str] = []
    pending_counts: Counter[str] = Counter()
    pending_unnamed = 0

    def _flush_pending(where: str) -> None:
        nonlocal pending_unnamed
        if pending_ids or pending_unnamed:
            missing = ", ".join(pending_ids) if pending_ids else f"{pending_unnamed} unnamed"
            errors.append(f"unmatched tool_call(s) before {where}: {missing}")
            pending_ids.clear()
            pending_counts.clear()
            pending_unnamed = 0

    for idx, turn in enumerate(turns):
        if turn.role == "tool":
            if not pending_ids and pending_unnamed == 0:
                errors.append(
                    f"turn[{idx}]: orphaned tool result (tool_call_id={turn.tool_call_id!r})"
                )
            elif turn.tool_call_id:
                if pending_counts[turn.tool_call_id] > 0:
                    pending_counts[turn.tool_call_id] -= 1
                    if pending_counts[turn.tool_call_id] == 0:
                        del pending_counts[turn.tool_call_id]
                    pending_ids.remove(turn.tool_call_id)
                else:
                    errors.append(
                        f"turn[{idx}]: tool result id {turn.tool_call_id!r} "
                        "does not match any open assistant tool_call"
                    )
            elif pending_unnamed > 0:
                pending_unnamed -= 1
            elif pending_ids:
                # Unnamed tool turn matched positionally against earliest pending call.
                matched = pending_ids.pop(0)
                pending_counts[matched] -= 1
                if pending_counts[matched] == 0:
                    del pending_counts[matched]
            continue

        # Anthropic user messages may place text blocks before tool_result blocks in the same
        # wire message, parsed as [user(text), tool(result)]. Do not flush pending tool calls
        # when an Anthropic user turn is immediately followed by matching tool turns.
        if (
            protocol == "anthropic"
            and turn.role == "user"
            and (pending_ids or pending_unnamed)
            and idx + 1 < len(turns)
            and turns[idx + 1].role == "tool"
        ):
            continue

        _flush_pending(f"turn[{idx}] ({turn.role})")
        if turn.role == "assistant" and turn.tool_calls:
            for call in turn.tool_calls:
                if call.id:
                    pending_ids.append(call.id)
                    pending_counts[call.id] += 1
                else:
                    pending_unnamed += 1

    _flush_pending("end of conversation")

    # Anthropic alternation check: map tool turns into the user side (where Anthropic places
    # tool_result content blocks), collapse adjacent user/tool turns into one user message, and
    # ensure no two assistant messages appear back-to-back.
    if protocol == "anthropic":
        prev_wire_role: str | None = None
        for idx, turn in enumerate(turns):
            wire_role = "assistant" if turn.role == "assistant" else "user"
            if wire_role == "assistant" and prev_wire_role == "assistant":
                errors.append(f"turn[{idx}]: consecutive assistant turns violate anthropic order")
            prev_wire_role = wire_role

    return errors


def compact_conversation(
    conversation: Conversation,
    measure: Callable[[Conversation], tuple[bool, int]],
    *,
    max_prompt_tokens: int,
    config: CompactionConfig | None = None,
    protocol: ProtocolKind = "openai",
    require_user_start: bool | None = None,
) -> tuple[Conversation, CompactionReport]:
    """Drop oldest atomic exchanges to keep ``conversation`` within prompt bounds.

    Args:
        conversation: Input conversation (``system`` and ``tools`` are preserved byte-exact).
        measure: Callback returning ``(fits_hard_limit, token_count)`` for a candidate
            conversation.
        max_prompt_tokens: Hard prompt-token budget (must be >= 1).
        config: Watermark and retention settings; defaults to :class:`CompactionConfig`.
        protocol: Target wire protocol (``"openai"`` or ``"anthropic"``).
        require_user_start: Override whether every cut must start on a ``user`` turn.
            Defaults to ``True`` for both protocols (pass ``False`` explicitly when
            leading ``assistant`` turns are allowed).

    Returns:
        ``(compacted_conversation, report)``.

    Raises:
        ContextLengthError: If even preserving only ``config.preserve_recent_exchanges``
            cannot fit within ``max_prompt_tokens``.
    """
    if isinstance(max_prompt_tokens, bool) or max_prompt_tokens < 1:
        raise ValueError(f"max_prompt_tokens must be >= 1, got {max_prompt_tokens}")
    cfg = config if config is not None else CompactionConfig()
    # Anchor compaction cuts on user turns by default for both Anthropic and OpenAI so strict
    # alternating chat templates (e.g. Gemma, Mistral) never receive a leading assistant turn.
    user_start = True if require_user_start is None else require_user_start

    fits, initial_tokens = measure(conversation)
    high_limit = max(1, int(max_prompt_tokens * cfg.high_watermark))
    target_limit = max(1, int(max_prompt_tokens * cfg.target_watermark))

    if fits and initial_tokens <= max_prompt_tokens and initial_tokens <= high_limit:
        return conversation, CompactionReport(
            dropped_exchanges=0,
            dropped_turns=0,
            before_tokens=initial_tokens,
            after_tokens=initial_tokens,
            protocol=protocol,
        )

    exchanges = group_exchanges(conversation.turns, require_user_start=user_start)
    max_drop = len(exchanges) - cfg.preserve_recent_exchanges
    if max_drop <= 0:
        if fits and initial_tokens <= max_prompt_tokens:
            return conversation, CompactionReport(
                dropped_exchanges=0,
                dropped_turns=0,
                before_tokens=initial_tokens,
                after_tokens=initial_tokens,
                protocol=protocol,
            )
        raise ContextLengthError(
            prompt_tokens=initial_tokens,
            output_tokens=1,
            max_context_tokens=max_prompt_tokens + 1,
        )

    def candidate_from(start: int) -> Conversation:
        kept = tuple(turn for exchange in exchanges[start:] for turn in exchange.turns)
        return Conversation(
            system=conversation.system,
            turns=kept,
            tools=conversation.tools,
        )

    # Bisect for the fewest dropped exchanges that bring token count down to target_limit.
    goal = min(target_limit, max_prompt_tokens)
    low, high = 1, max_drop
    best_target: tuple[Conversation, int, int] | None = None
    best_hard: tuple[Conversation, int, int] | None = None
    while low <= high:
        start = (low + high) // 2
        candidate = candidate_from(start)
        ok, count = measure(candidate)
        if ok and count <= max_prompt_tokens and (best_hard is None or start < best_hard[1]):
            best_hard = (candidate, start, count)
        if ok and count <= goal:
            best_target = (candidate, start, count)
            high = start - 1
        else:
            low = start + 1

    chosen = best_target
    if chosen is None:
        # Could not reach target_limit without dropping below preserve_recent_exchanges.
        # Bisect below best_hard for the fewest dropped exchanges that fit max_prompt_tokens.
        if best_hard is not None:
            h_low, h_high = 1, best_hard[1] - 1
            while h_low <= h_high:
                start = (h_low + h_high) // 2
                candidate = candidate_from(start)
                ok, count = measure(candidate)
                if ok and count <= max_prompt_tokens:
                    best_hard = (candidate, start, count)
                    h_high = start - 1
                else:
                    h_low = start + 1
            chosen = best_hard
        else:
            last_candidate = candidate_from(max_drop)
            ok, count = measure(last_candidate)
            if ok and count <= max_prompt_tokens:
                chosen = (last_candidate, max_drop, count)
            else:
                raise ContextLengthError(
                    prompt_tokens=count,
                    output_tokens=1,
                    max_context_tokens=max_prompt_tokens + 1,
                )

    compacted, start, after_tokens = chosen
    dropped_turns = sum(len(exchange.turns) for exchange in exchanges[:start])
    report = CompactionReport(
        dropped_exchanges=start,
        dropped_turns=dropped_turns,
        before_tokens=initial_tokens,
        after_tokens=after_tokens,
        protocol=protocol,
    )
    _LOG.info(
        "compacted conversation (%s): dropped %d exchange(s) (%d turn(s)), %d -> %d tokens "
        "(limit=%d, target=%d)",
        protocol,
        report.dropped_exchanges,
        report.dropped_turns,
        report.before_tokens,
        report.after_tokens,
        max_prompt_tokens,
        goal,
    )
    return compacted, report
