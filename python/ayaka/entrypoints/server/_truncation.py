"""Turn-preserving conversation truncation for opt-in over-long handling.

Delegates atomic turn grouping and compaction to
:mod:`ayaka.entrypoints.server.compaction` while preserving the existing
:func:`group_turns`, :func:`truncate_conversation`, :func:`encode_truncated_chat`,
and :func:`render_truncated_chat` call sites.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from ayaka.core.errors import ContextLengthError
from ayaka.entrypoints.server.compaction import (
    CompactionConfig,
    ProtocolKind,
    compact_conversation,
    group_exchanges,
)
from ayaka.tokenizers.contracts import EncodeOptions

if TYPE_CHECKING:
    from collections.abc import Callable

    from ayaka.configs.tokenizer import EncodeResult
    from ayaka.entrypoints.conversation import Conversation, Turn
    from ayaka.entrypoints.render.selection import PromptRenderer, RenderedChat, RenderRequest
    from ayaka.tokenizers.service import TokenizerService

__all__ = [
    "encode_truncated_chat",
    "group_turns",
    "render_truncated_chat",
    "truncate_conversation",
]

_STRICT_LIMIT_CONFIG = CompactionConfig(
    high_watermark=1.0,
    target_watermark=1.0,
    preserve_recent_exchanges=1,
)


def group_turns(turns: tuple[Turn, ...]) -> list[tuple[Turn, ...]]:
    """Group turns into atomic truncation units.

    An assistant turn that made tool calls is grouped with all matching
    ``tool`` result turns so a tool call is never separated from its results.
    """
    return [exchange.turns for exchange in group_exchanges(turns, require_user_start=False)]


def truncate_conversation(
    conversation: Conversation,
    fits_within: Callable[[Conversation], tuple[bool, int]],
    *,
    max_prompt_tokens: int,
) -> tuple[Conversation, int]:
    """Drop oldest atomic turn groups until ``conversation`` fits ``max_prompt_tokens``.

    ``fits_within`` takes a candidate :class:`Conversation` and returns
    ``(fits, token_count)``. Returning ``(False, token_count)`` when the prompt
    exceeds the model or KV limit triggers dropping another oldest group.

    Raises:
        ContextLengthError: If even the system prompt, tools and final turn group
            exceed ``max_prompt_tokens``.
    """
    compacted, report = compact_conversation(
        conversation,
        fits_within,
        max_prompt_tokens=max_prompt_tokens,
        config=_STRICT_LIMIT_CONFIG,
        protocol="openai",
        require_user_start=False,
    )
    return compacted, report.dropped_turns


def encode_truncated_chat(
    service: TokenizerService,
    conversation: Conversation,
    *,
    max_prompt_tokens: int,
    vouch: bool,
    protocol: ProtocolKind = "openai",
    config: CompactionConfig | None = None,
) -> EncodeResult:
    """Compact oldest exchanges if needed and encode ``conversation`` synchronously."""

    def fits(candidate: Conversation) -> tuple[bool, int]:
        try:
            res = service.encode(
                candidate.template_data(), EncodeOptions(max_output_tokens=1), vouch=False
            )
        except ContextLengthError as exc:
            return False, exc.prompt_tokens
        n_tokens = len(res.token_ids)
        return n_tokens <= max_prompt_tokens, n_tokens

    trimmed, _ = compact_conversation(
        conversation,
        fits,
        max_prompt_tokens=max_prompt_tokens,
        config=config if config is not None else _STRICT_LIMIT_CONFIG,
        protocol=protocol,
    )
    return service.encode(trimmed.template_data(), EncodeOptions(max_output_tokens=1), vouch=vouch)


def render_truncated_chat(
    renderer: PromptRenderer,
    request: RenderRequest,
    *,
    max_prompt_tokens: int,
    vouch: bool,
    protocol: ProtocolKind = "openai",
    config: CompactionConfig | None = None,
) -> RenderedChat:
    """Compact oldest exchanges if needed, then render ``request`` with its own thinking."""
    cached: dict[int, tuple[Conversation, RenderedChat]] = {}

    def fits(candidate: Conversation) -> tuple[bool, int]:
        use_vouch = vouch if (not vouch or candidate is request.conversation) else False
        try:
            rendered = renderer.render(replace(request, conversation=candidate), vouch=use_vouch)
        except ContextLengthError as exc:
            return False, exc.prompt_tokens
        count = len(rendered.token_ids)
        if use_vouch == vouch and count <= max_prompt_tokens:
            cached[id(candidate)] = (candidate, rendered)
        return count <= max_prompt_tokens, count

    trimmed, _ = compact_conversation(
        request.conversation,
        fits,
        max_prompt_tokens=max_prompt_tokens,
        config=config if config is not None else _STRICT_LIMIT_CONFIG,
        protocol=protocol,
    )
    entry = cached.get(id(trimmed))
    rendered = (
        entry[1]
        if entry is not None and entry[0] is trimmed
        else renderer.render(replace(request, conversation=trimmed), vouch=vouch)
    )
    return replace(rendered, conversation=trimmed)
