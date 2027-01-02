"""What the server does with each top-level field of each request it accepts: one table.

Every field a client may send to a generation endpoint has one :class:`FieldRule` here, with a
reason a person can read. The rule says what happens when the field is present and not null:

* ``read``: the server uses it. A value it cannot serve is refused by the protocol's reader, for
  the reason the table gives (``modalities`` other than text, ``n`` other than 1).
* ``hint``: accepted; it does not change the answer. A debug log line says so.
* ``ignore``: accepted and unused.
* ``refuse``: 400 ``unsupported_feature``: the field would change the answer and the server
  cannot do it.
* ``invalid``: 400 ``invalid_request``: the request asks for something this server never does.

:func:`apply_policy` runs those decisions before a reader looks at the values; a field with no
rule is logged at debug and ignored, so a new client field is visible without breaking anything.
:func:`wire_reference` renders the table for ``docs/AI_REFERENCE.md``
(``tools/generate_wire_reference.py`` writes it; ``tests/test_docs.py`` checks it). Only top-level
fields are listed: the readers check what is inside them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from ayaka.core.errors import InvalidRequestError, UnsupportedFeatureError
from ayaka.entrypoints.wire.sampling import EXTENSION_FIELDS

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from ayaka.entrypoints.wire.reader import JsonObject

__all__ = [
    "ENDPOINTS",
    "EndpointPolicy",
    "FieldRule",
    "Rule",
    "apply_policy",
    "wire_reference",
]

_LOG = logging.getLogger("ayaka.serve")


class Rule(StrEnum):
    """What the server does with a field that is present and not null."""

    READ = "read"
    HINT = "hint"
    IGNORE = "ignore"
    REFUSE = "refuse"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class FieldRule:
    """One top-level field of one endpoint.

    Attributes:
        name: The field.
        rule: What the server does with it.
        reason: Why, in words a client author can act on; for a refusal it is the error text.
    """

    name: str
    rule: Rule
    reason: str


@dataclass(frozen=True, slots=True)
class EndpointPolicy:
    """The rules of one endpoint, in the order they are checked.

    Attributes:
        path: The endpoint, as routed.
        label: How log lines name it.
        rules: One rule per field.
    """

    path: str
    label: str
    rules: tuple[FieldRule, ...]

    def __post_init__(self) -> None:
        names = [rule.name for rule in self.rules]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.path}: a field has two rules")

    def rule(self, name: str) -> FieldRule | None:
        """The rule of ``name``, or ``None`` for a field the table does not know."""
        return next((rule for rule in self.rules if rule.name == name), None)

    @property
    def names(self) -> frozenset[str]:
        """Every field with a rule."""
        return frozenset(rule.name for rule in self.rules)


def _rules(rule: Rule, reason: str, *names: str) -> tuple[FieldRule, ...]:
    return tuple(FieldRule(name, rule, reason) for name in names)


_UNAVAILABLE: Final = "not available on this server"

#: The sampling fields every generation endpoint reads beyond its own specification.
_EXTENSIONS: Final = _rules(
    Rule.READ,
    "sampling, read by every generation endpoint (send it in extra_body)",
    *EXTENSION_FIELDS,
)

#: The queue priority every generation endpoint reads.
_PRIORITY: Final = _rules(
    Rule.READ,
    "higher first: orders the queue under --scheduling-policy priority, and the lowest "
    "priority is preempted first under any policy",
    "priority",
)

#: The time limits every generation endpoint reads.
_LATENCY: Final = (
    *_rules(
        Rule.READ,
        "milliseconds to the first token the caller aims for: orders the queue under "
        "--scheduling-policy slo_slack, and with --slo-admission the request is answered 429 "
        "when the work ahead of it is predicted to make it late; missing it ends nothing",
        "ttft_slo_ms",
    ),
    *_rules(
        Rule.READ,
        "milliseconds between generated tokens the caller aims for: with --step-composer "
        "mixed_budget, steps are kept that short while the request decodes; missing it ends "
        "nothing",
        "tbt_slo_ms",
    ),
    *_rules(
        Rule.READ,
        "seconds after which the request ends with a timeout, whether it was queued or running",
        "timeout_s",
    ),
)

#: The OpenAI sampling fields Chat Completions and Completions share.
_OPENAI_SAMPLING: Final = (
    *_rules(Rule.READ, "the model the request is for; another name is 404", "model"),
    *_rules(Rule.READ, "answer with server-sent events", "stream"),
    *_rules(Rule.READ, "include_usage adds a usage chunk at the end", "stream_options"),
    *_rules(Rule.READ, "sampling", "n", "temperature", "top_p", "stop", "logprobs"),
    *_EXTENSIONS,
    *_PRIORITY,
    *_LATENCY,
    *_rules(
        Rule.READ,
        "alternatives per prompt token (0 to 20): adds prompt_logprobs to the answer and skips "
        "the prefix cache; refused with stream",
        "prompt_logprobs",
    ),
    *_rules(
        Rule.IGNORE,
        "accounting and storage fields; nothing is stored",
        "user",
        "metadata",
        "store",
        "service_tier",
    ),
)

_CHAT: Final = EndpointPolicy(
    "/v1/chat/completions",
    "chat completions",
    (
        *_rules(Rule.READ, "the conversation", "messages"),
        *_OPENAI_SAMPLING,
        *_rules(Rule.READ, "capped by the room the prompt leaves", "max_tokens"),
        *_rules(Rule.READ, "the output limit; wins over max_tokens", "max_completion_tokens"),
        *_rules(Rule.READ, "alternatives per token, with logprobs", "top_logprobs"),
        *_rules(
            Rule.READ,
            "function tools; a call needs --tool-call-parser",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
        ),
        *_rules(
            Rule.READ,
            "structured answer format: text, json_object, json_schema, regex, choice, "
            "grammar, or structural_tag",
            "response_format",
        ),
        *_rules(
            Rule.READ,
            "structured output constraints (regex, choice, grammar, structural tag)",
            "guided_regex",
            "guided_choice",
            "guided_grammar",
            "structural_tag",
        ),
        *_rules(Rule.READ, "only text output is available", "modalities"),
        *_rules(
            Rule.READ,
            "request-scoped thinking: none disables it, minimal..max sets effort and, with "
            "--reasoning-parser, a reasoning token budget",
            "reasoning_effort",
        ),
        *_rules(
            Rule.READ,
            "extra keyword arguments passed to the model's chat template",
            "chat_template_kwargs",
        ),
        *_rules(
            Rule.READ,
            "continue the trailing assistant message instead of opening a new turn",
            "continue_final_message",
        ),
        *_rules(Rule.READ, "predicted output hint for speculative decoding", "prediction"),
        *_rules(
            Rule.REFUSE,
            "the deprecated function fields are not served; use tools",
            "functions",
            "function_call",
        ),
        *_rules(Rule.REFUSE, _UNAVAILABLE, "audio", "web_search_options"),
    ),
)

_COMPLETIONS: Final = EndpointPolicy(
    "/v1/completions",
    "completions",
    (
        *_rules(
            Rule.READ,
            "a string, an array of token ids, or an array of up to 2048 of either; the choices "
            "of prompt p start at index p * n",
            "prompt",
        ),
        *_OPENAI_SAMPLING,
        *_rules(
            Rule.READ,
            "the output limit (default: 16), capped by the room the prompt leaves; 0 returns no "
            "generated text, to score a prompt with echo and logprobs",
            "max_tokens",
        ),
        *_rules(
            Rule.READ,
            "start each choice with its prompt; with logprobs the prompt's tokens are covered "
            "too, which skips the prefix cache and is refused with stream",
            "echo",
        ),
        *_rules(
            Rule.READ,
            "candidates drawn per prompt (at least n), of which the n with the highest mean "
            "logprob are returned; above n it is refused with stream",
            "best_of",
        ),
        *_rules(Rule.REFUSE, "fill-in-the-middle is not available", "suffix"),
        *_rules(
            Rule.REFUSE,
            "structured output is not available here; use /v1/chat/completions",
            "response_format",
            "guided_regex",
            "guided_choice",
            "guided_grammar",
            "structural_tag",
        ),
    ),
)

_RESPONSES: Final = EndpointPolicy(
    "/v1/responses",
    "responses",
    (
        *_rules(Rule.READ, "the model the request is for; another name is 404", "model"),
        *_rules(Rule.READ, "the conversation and the system prompt", "input", "instructions"),
        *_rules(
            Rule.READ,
            "function tools; a call needs --tool-call-parser",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
        ),
        *_rules(Rule.READ, "capped by the room the prompt leaves", "max_output_tokens"),
        *_rules(Rule.READ, "sampling", "temperature", "top_p", "stop"),
        *_EXTENSIONS,
        *_PRIORITY,
        *_LATENCY,
        *_rules(
            Rule.READ,
            "alternatives per token; adds token logprobs to every output_text part",
            "top_logprobs",
        ),
        *_rules(
            Rule.READ,
            "message.output_text.logprobs adds token logprobs; other values have no effect",
            "include",
        ),
        *_rules(Rule.READ, "answer with server-sent events", "stream"),
        *_rules(Rule.READ, "text.format: json_object or json_schema, enforced", "text"),
        *_rules(
            Rule.READ,
            "disabled (default) or auto to drop oldest turns to fit context",
            "truncation",
        ),
        *_rules(Rule.READ, "one answer per request; 1 only", "n"),
        *_rules(
            Rule.READ,
            "retain response in the session store for previous_response_id "
            "(false by default for standalone requests)",
            "store",
        ),
        *_rules(
            Rule.READ,
            "continue a stored response without resending prior conversation turns",
            "previous_response_id",
        ),
        *_rules(Rule.READ, "echoed in the response object", "metadata"),
        *_rules(
            Rule.READ,
            "reasoning.effort or reasoning.enabled controls request-scoped thinking; effort sets "
            "a reasoning token budget with --reasoning-parser",
            "reasoning",
        ),
        *_rules(
            Rule.IGNORE,
            "accounting, caching and output-selection fields with no effect here",
            "stream_options",
            "user",
            "prompt_cache_key",
            "safety_identifier",
            "service_tier",
            "client_metadata",
        ),
        *_rules(
            Rule.INVALID,
            "named conversation objects are not supported; use previous_response_id",
            "conversation",
        ),
        *_rules(Rule.REFUSE, _UNAVAILABLE, "background", "prompt", "max_tool_calls"),
    ),
)

#: The Messages fields that make the prompt, which count_tokens reads too.
_MESSAGES_PROMPT: Final = (
    *_rules(Rule.READ, "the model the request is for; another name is 404", "model"),
    *_rules(Rule.READ, "the conversation and the system prompt", "messages", "system"),
    *_rules(Rule.READ, "client tools; a call needs --tool-call-parser", "tools", "tool_choice"),
    *_rules(
        Rule.READ,
        "type disabled, enabled, or adaptive controls request-scoped thinking; "
        "budget_tokens caps the reasoning when --reasoning-parser is set",
        "thinking",
    ),
    *_rules(Rule.READ, "one answer per request; 1 only", "n"),
    *_rules(Rule.REFUSE, _UNAVAILABLE, "container", "mcp_servers"),
)

#: The Messages fields that shape the answer, not the prompt.
_MESSAGES_ANSWER: Final = (
    "max_tokens",
    "stop_sequences",
    "temperature",
    "top_p",
    *EXTENSION_FIELDS,
    "priority",
    "ttft_slo_ms",
    "tbt_slo_ms",
    "timeout_s",
    "stream",
    "output_format",
    "output_config",
)

_MESSAGES_IGNORED: Final = (
    *_rules(
        Rule.IGNORE,
        "accounting fields; the prefix cache works without cache_control",
        "metadata",
        "service_tier",
        "cache_control",
    ),
    *_rules(
        Rule.IGNORE,
        "server-side context editing is not available; the prompt is used as sent",
        "context_management",
    ),
)

_MESSAGES: Final = EndpointPolicy(
    "/v1/messages",
    "messages",
    (
        *_MESSAGES_PROMPT,
        *_rules(Rule.READ, "required; capped by the room the prompt leaves", "max_tokens"),
        *_rules(Rule.READ, "sampling", "stop_sequences", "temperature", "top_p"),
        *_EXTENSIONS,
        *_PRIORITY,
        *_LATENCY,
        *_rules(Rule.READ, "answer with server-sent events", "stream"),
        *_rules(
            Rule.READ,
            "json_schema output, enforced",
            "output_format",
            "output_config",
        ),
        *_MESSAGES_IGNORED,
    ),
)

_COUNT_TOKENS: Final = EndpointPolicy(
    "/v1/messages/count_tokens",
    "count_tokens",
    (
        *_MESSAGES_PROMPT,
        *_rules(Rule.IGNORE, "counting reads only the prompt", *_MESSAGES_ANSWER),
        *_MESSAGES_IGNORED,
    ),
)

_TOKENIZE: Final = EndpointPolicy(
    "/tokenize",
    "tokenize",
    (
        *_rules(Rule.READ, "the model the request is for; another name is 404", "model"),
        *_rules(Rule.READ, "text to tokenize; give it or messages", "prompt"),
        *_rules(Rule.READ, "BOS/EOS around prompt (true)", "add_special_tokens"),
        *_rules(
            Rule.READ,
            "a Chat Completions conversation, rendered as a chat request would be",
            "messages",
            "tools",
            "tool_choice",
            "chat_template_kwargs",
            "continue_final_message",
        ),
        *_rules(Rule.READ, "also answer each token's string", "return_token_strs"),
    ),
)

_DETOKENIZE: Final = EndpointPolicy(
    "/detokenize",
    "detokenize",
    (
        *_rules(Rule.READ, "the model the request is for; another name is 404", "model"),
        *_rules(Rule.READ, "token ids to turn into text", "tokens"),
    ),
)

_GENERATE: Final = EndpointPolicy(
    "/generate",
    "generate",
    (
        *_rules(Rule.READ, "the model the request is for; another name is 404", "model"),
        *_rules(Rule.READ, "token ids of the prompt; give them or prompt", "prompt_token_ids"),
        *_rules(Rule.READ, "text of the prompt, tokenized as a Completions prompt", "prompt"),
        *_rules(Rule.READ, "the output limit (default: what the context leaves)", "max_tokens"),
        *_rules(Rule.READ, "answer with server-sent events", "stream"),
        *_rules(Rule.READ, "sampling", "n", "temperature", "top_p", "stop"),
        *_rules(Rule.READ, "alternatives per output token (0 to 20)", "logprobs"),
        *_rules(
            Rule.READ,
            "alternatives per prompt token (0 to 20); skips the prefix cache",
            "prompt_logprobs",
        ),
        *_EXTENSIONS,
        *_PRIORITY,
        *_LATENCY,
    ),
)

#: The policy of every endpoint that reads a request body, by path.
ENDPOINTS: Final[Mapping[str, EndpointPolicy]] = MappingProxyType(
    {
        policy.path: policy
        for policy in (
            _CHAT,
            _COMPLETIONS,
            _RESPONSES,
            _MESSAGES,
            _COUNT_TOKENS,
            _TOKENIZE,
            _DETOKENIZE,
            _GENERATE,
        )
    }
)


def apply_policy(body: JsonObject, path: str) -> None:
    """Refuse, log and pass the top-level fields of ``body`` by the table of ``path``.

    Fields are checked in table order, so the first refused field is the one named.

    Raises:
        UnsupportedFeatureError: For a ``refuse`` field that is present and not null.
        InvalidRequestError: For an ``invalid`` field that is present and not null.
    """
    policy = ENDPOINTS[path]
    for rule in policy.rules:
        if not body.has(rule.name):
            continue
        match rule.rule:
            case Rule.REFUSE:
                raise UnsupportedFeatureError(
                    f"{rule.name}: {rule.reason}",
                    context={"features": (rule.name,), "param": rule.name},
                )
            case Rule.INVALID:
                raise InvalidRequestError(
                    f"{rule.name}: {rule.reason}", context={"param": rule.name}
                )
            case Rule.HINT:
                _LOG.debug("%s: %s is a hint; %s", policy.label, rule.name, rule.reason)
            case Rule.READ | Rule.IGNORE:
                pass
    unknown = body.unknown(policy.names)
    if unknown:
        _LOG.debug("%s: ignoring unknown fields %s", policy.label, unknown)


def wire_reference() -> str:
    """The table as the Markdown section of ``docs/AI_REFERENCE.md``, one table per endpoint."""
    lines: list[str] = []
    for policy in ENDPOINTS.values():
        lines += [f"`POST {policy.path}`", "", "| Field | Rule | Why |", "| --- | --- | --- |"]
        lines += [
            f"| `{rule.name}` | {rule.rule} | {rule.reason} |" for rule in _sorted(policy.rules)
        ]
        lines.append("")
    return "\n".join(lines)


def _sorted(rules: Iterable[FieldRule]) -> list[FieldRule]:
    """Rules grouped by kind (read, hint, ignore, refuse, invalid), in table order inside each."""
    order = list(Rule)
    return sorted(rules, key=lambda rule: order.index(rule.rule))
