"""The OpenAI wire formats: reading Chat Completions and Completions requests, and the shapes
of their answers and errors.

Reading follows one policy for every field:

* An optional field this server does not know is ignored and named in a debug log line; clients
  add fields faster than servers learn them.
* A known field that would change the answer and that Ayaka cannot honour is refused with 400,
  naming it. Nothing is accepted and then quietly done differently.
* Sampling fields are read by :func:`~ayaka.entrypoints.wire.sampling.read_sampling`, the same
  reader every generation endpoint uses, and go to ``SamplingParams`` as they are.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

from ayaka.core.constraints import ConstraintKind, StructuralTagItem, StructuralTagSpec
from ayaka.core.errors import InvalidRequestError, UnsupportedFeatureError
from ayaka.core.types import FinishReason
from ayaka.entrypoints.conversation import (
    PART_SEPARATOR,
    ConversationBuilder,
    OutputRequest,
    ToolCall,
    ToolSpec,
    parse_arguments,
)
from ayaka.entrypoints.render.reasoning import ThinkingRequest, parse_reasoning_effort
from ayaka.entrypoints.server.openai.prediction import parse_prediction
from ayaka.entrypoints.wire.policy import apply_policy
from ayaka.entrypoints.wire.reader import JsonObject, SamplingFields
from ayaka.entrypoints.wire.sampling import (
    LatencyFields,
    read_latency,
    read_priority,
    read_sampling,
)
from ayaka.multimodal.png import decode_data_url_image

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ayaka.core.multimodal import ImageInput
    from ayaka.core.outputs import TokenLogprob
    from ayaka.entrypoints.conversation import (
        Collected,
        Conversation,
        FinishEvent,
        UsageEvent,
    )
    from ayaka.entrypoints.server.failures import ApiFailure

__all__ = [
    "ChatRequest",
    "CompletionRequest",
    "chat_finish_reason",
    "chat_message",
    "openai_error",
    "openai_usage",
    "parse_chat_request",
    "parse_completion_request",
]

_LOG = logging.getLogger("ayaka.serve")


def openai_error(failure: ApiFailure) -> dict[str, object]:
    """An error body in OpenAI's shape: the row's type, and the code itself."""
    return {
        "error": {
            "message": failure.message,
            "type": failure.row.openai_type,
            "param": failure.param,
            "code": failure.code,
        }
    }


def _prompt_logprobs(body: JsonObject) -> int | None:
    """``prompt_logprobs`` (a vLLM extension): alternatives per prompt token, or ``None``.

    The prompt's logprobs come once, in the whole answer; a stream has nowhere to put them.
    """
    value = body.integer("prompt_logprobs")
    if value is not None and body.flag("stream"):
        raise _unsupported("prompt_logprobs", "not available with stream; send it without")
    return value


def _unsupported(field: str, why: str) -> UnsupportedFeatureError:
    return UnsupportedFeatureError(
        f"{field}: {why}", context={"features": (field,), "param": field}
    )


# -- stream options ---------------------------------------------------------------------------


def _stream_options(body: JsonObject) -> bool:
    options = body.child("stream_options")
    return options is not None and options.flag("include_usage")


# -- chat completions -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ChatRequest:
    """A Chat Completions request, read and checked.

    Attributes:
        model: The model the client asked for, or ``None``.
        conversation: The messages and tools.
        sampling: The sampling fields, without ``max_tokens``: the server builds them once
            it has capped ``max_tokens`` by the room the prompt leaves.
        max_tokens: The client's limit on generated tokens, or ``None``.
        stream: Whether to answer with server-sent events.
        include_usage: Whether a streamed answer ends with a usage chunk.
        tools: Whether the model may call the tools.
        parallel_tool_calls: Whether it may call several in one answer.
        output: The shape the answer must have (``response_format``, ``tool_choice``,
            ``strict``).
    """

    model: str | None
    conversation: Conversation
    sampling: SamplingFields
    max_tokens: int | None
    stream: bool
    include_usage: bool
    tools: bool
    parallel_tool_calls: bool
    output: OutputRequest = dataclasses.field(default_factory=OutputRequest)
    thinking: ThinkingRequest = dataclasses.field(default_factory=ThinkingRequest)
    chat_template_kwargs: Mapping[str, object] = dataclasses.field(
        default_factory=dict[str, object]
    )
    continue_final_message: bool = False
    named_tool_choice: bool = False
    prediction: str | None = None
    priority: int = 0
    latency: LatencyFields = dataclasses.field(default_factory=LatencyFields)


def parse_chat_request(body: JsonObject) -> ChatRequest:
    """Read a Chat Completions request.

    Raises:
        InvalidRequestError: For a malformed field, naming it.
        UnsupportedFeatureError: For a field that would change the answer and is not available.
    """
    apply_policy(body, "/v1/chat/completions")
    modalities = body.array("modalities")
    if modalities is not None and any(item != "text" for item in modalities):
        raise _unsupported("modalities", "only text output is available")
    response, schema = response_format(body.child("response_format"), "response_format")
    guided_regex = body.string("guided_regex")
    guided_grammar = body.string("guided_grammar")
    raw_choices = body.raw("guided_choice")
    guided_choices: tuple[str, ...] = ()
    if raw_choices is not None:
        if not isinstance(raw_choices, list) or not all(
            isinstance(item, str) and item for item in cast("list[object]", raw_choices)
        ):
            raise InvalidRequestError(
                "guided_choice: must be a non-empty array of strings",
                context={"param": "guided_choice"},
            )
        guided_choices = tuple(cast("list[str]", raw_choices))
        if not guided_choices:
            raise InvalidRequestError(
                "guided_choice: must be a non-empty array of strings",
                context={"param": "guided_choice"},
            )
    rf_child = body.child("response_format")
    rf_type = rf_child.string("type") if rf_child is not None else None
    structural_spec = _parse_structural_tag(body.child("structural_tag"), "structural_tag")
    pattern: str | None = None
    choices: tuple[str, ...] = ()
    grammar: str | None = None
    if rf_type == "regex" and rf_child is not None:
        response = ConstraintKind.REGEX
        pattern = rf_child.text("regex")
    elif rf_type == "choice" and rf_child is not None:
        response = ConstraintKind.CHOICE
        choices = _parse_choice_array(rf_child, "response_format.choices")
    elif rf_type == "grammar" and rf_child is not None:
        response = ConstraintKind.GRAMMAR
        grammar = rf_child.text("grammar")
    elif rf_type == "structural_tag" and rf_child is not None:
        response = ConstraintKind.STRUCTURAL_TAG
        structural_spec = _parse_structural_tag(
            rf_child.child("structural_tag") or rf_child, "response_format.structural_tag"
        )
    elif guided_regex is not None:
        response = ConstraintKind.REGEX
        pattern = guided_regex
    elif guided_choices:
        response = ConstraintKind.CHOICE
        choices = guided_choices
    elif guided_grammar is not None:
        response = ConstraintKind.GRAMMAR
        grammar = guided_grammar
    elif structural_spec is not None:
        response = ConstraintKind.STRUCTURAL_TAG

    effort_raw = body.string("reasoning_effort")
    effort = None
    if effort_raw is not None:
        try:
            effort = parse_reasoning_effort(effort_raw, where="reasoning_effort")
        except ValueError as exc:
            raise InvalidRequestError(str(exc), context={"param": "reasoning_effort"}) from exc

    template_kwargs_obj = body.child("chat_template_kwargs")
    template_kwargs = dict(template_kwargs_obj.data) if template_kwargs_obj is not None else {}
    continue_final = body.flag("continue_final_message")

    builder = ConversationBuilder()
    messages = body.objects("messages")
    if not messages:
        raise InvalidRequestError(
            "messages: must be a non-empty array", context={"param": "messages"}
        )
    for message in messages:
        _chat_message(message, builder)
    conversation = builder.build()
    if continue_final and conversation.turns[-1].role != "assistant":
        raise InvalidRequestError(
            "continue_final_message: requires a final assistant message",
            context={"param": "continue_final_message"},
        )
    tools, choice, strict = _chat_tools(body, builder)
    conversation = builder.build()

    max_tokens = body.integer("max_completion_tokens")
    if max_tokens is None:
        max_tokens = body.integer("max_tokens")
    logprobs = body.integer("top_logprobs") if body.flag("logprobs") else None
    if body.flag("logprobs") and logprobs is None:
        logprobs = 0
    return ChatRequest(
        model=body.string("model"),
        conversation=conversation,
        sampling=read_sampling(
            body,
            "/v1/chat/completions",
            logprobs=logprobs,
            prompt_logprobs=_prompt_logprobs(body),
        ),
        max_tokens=max_tokens,
        stream=body.flag("stream"),
        include_usage=_stream_options(body),
        tools=tools,
        parallel_tool_calls=body.flag("parallel_tool_calls", default=True),
        output=OutputRequest(
            response=response,
            schema=schema,
            pattern=pattern,
            choices=choices,
            grammar=grammar,
            structural_tag=structural_spec,
            tool_choice=choice,
            strict=strict,
        ),
        thinking=ThinkingRequest(effort=effort),
        chat_template_kwargs=template_kwargs,
        continue_final_message=continue_final,
        named_tool_choice=choice not in ("auto", "required"),
        prediction=parse_prediction(body.child("prediction")),
        priority=read_priority(body),
        latency=read_latency(body),
    )


def response_format(
    value: JsonObject | None, field: str
) -> tuple[ConstraintKind | None, Mapping[str, object] | None]:
    """A JSON answer an OpenAI request asks for: ``(kind, schema)``, or ``(None, None)`` for text.

    Reads Chat Completions' ``response_format`` and Responses' ``text.format``:
    ``{"type": "json_object"}``, or ``{"type": "json_schema", "schema": {...}}`` with the schema
    at the top (Responses) or under ``json_schema`` (Chat Completions). A schema is always
    enforced; ``strict`` changes nothing.

    Raises:
        InvalidRequestError: For an unknown type or a missing schema, naming the field.
    """
    if value is None:
        return None, None
    kind = value.string("type")
    if kind in (None, "text"):
        return None, None
    if kind == "json_object":
        return ConstraintKind.JSON_OBJECT, None
    if kind in ("regex", "choice", "grammar", "structural_tag"):
        return None, None
    if kind != "json_schema":
        raise InvalidRequestError(
            f"{field}.type: must be text, json_object, json_schema, regex, choice, grammar "
            "or structural_tag",
            context={"param": field},
        )
    holder = value.child("json_schema") or value
    schema = holder.child("schema")
    if schema is None:
        raise InvalidRequestError(
            f"{holder.where('schema')}: a json_schema answer needs a schema",
            context={"param": field},
        )
    return ConstraintKind.JSON_SCHEMA, schema.data


def _parse_choice_array(holder: JsonObject, field: str) -> tuple[str, ...]:
    raw = holder.raw("choices")
    if not isinstance(raw, list) or not all(
        isinstance(item, str) and item for item in cast("list[object]", raw)
    ):
        raise InvalidRequestError(
            f"{field}: must be a non-empty array of non-empty strings", context={"param": field}
        )
    values = tuple(cast("list[str]", raw))
    if not values:
        raise InvalidRequestError(
            f"{field}: must be a non-empty array of non-empty strings", context={"param": field}
        )
    return values


def _parse_structural_tag(value: JsonObject | None, field: str) -> StructuralTagSpec | None:
    if value is None:
        return None
    tags_raw = (
        value.objects("structures")
        if value.raw("structures") is not None
        else value.objects("tags")
    )
    if not tags_raw:
        raise InvalidRequestError(
            f"{field}: requires at least one tag definition", context={"param": field}
        )
    items: list[StructuralTagItem] = []
    for entry in tags_raw:
        begin = entry.text("begin")
        end = entry.string("end") or ""
        schema_child = entry.child("schema")
        grammar = entry.string("grammar")
        items.append(
            StructuralTagItem(
                begin=begin,
                schema=schema_child.data if schema_child is not None else None,
                grammar=grammar,
                end=end,
            )
        )
    triggers_raw = value.array("triggers")
    triggers = (
        tuple(str(item) for item in triggers_raw if isinstance(item, str) and item)
        if triggers_raw is not None
        else ()
    )
    return StructuralTagSpec(
        tags=tuple(items),
        triggers=triggers,
        at_least_one=value.flag("at_least_one", default=False),
        stop_after_first=value.flag("stop_after_first", default=False),
    )


def _content_parts(
    message: JsonObject, key: str, *, allow_null: bool, allow_images: bool
) -> tuple[str, tuple[ImageInput, ...]]:
    """A message's content as text plus optional images: a string or an array of parts."""
    content = message.raw(key)
    where = message.where(key)
    if content is None:
        if allow_null:
            return "", ()
        raise InvalidRequestError(f"{where}: is required", context={"param": where})
    if isinstance(content, str):
        return content, ()
    if not isinstance(content, list):
        raise InvalidRequestError(
            f"{where}: must be a string or an array of parts", context={"param": where}
        )
    texts: list[str] = []
    images: list[ImageInput] = []
    for i, item in enumerate(cast("list[object]", content)):
        part = JsonObject.of(item, f"{where}[{i}]")
        kind = part.string("type")
        if kind in ("text", "input_text", "output_text"):
            texts.append(part.text("text"))
        elif kind == "refusal":
            texts.append(part.text("refusal"))
        elif kind in ("image_url", "input_image"):
            if not allow_images:
                raise InvalidRequestError(
                    f"{part.where('type')}: images are supported on user messages only",
                    context={"param": part.where("type")},
                )
            raw_field = part.raw("image_url")
            if isinstance(raw_field, dict):
                child = part.child("image_url")
                assert child is not None  # noqa: S101  # dict check above
                url = child.text("url")
                url_where = child.where("url")
            elif isinstance(raw_field, str):
                url = raw_field
                url_where = part.where("image_url")
            else:
                raise InvalidRequestError(
                    f"{part.where('image_url')}: must be {{url: ...}} or a data URL string",
                    context={"param": part.where("image_url")},
                )
            images.append(decode_data_url_image(url, where=url_where))
        else:
            raise _unsupported(part.where("type"), f"content parts of type {kind!r}")
    return PART_SEPARATOR.join(texts), tuple(images)


def _text_parts(message: JsonObject, key: str, *, allow_null: bool) -> str:
    text, _ = _content_parts(message, key, allow_null=allow_null, allow_images=False)
    return text


def _chat_message(message: JsonObject, builder: ConversationBuilder) -> None:
    role = message.text("role")
    match role:
        case "system" | "developer":
            builder.system(_text_parts(message, "content", allow_null=False))
        case "user":
            text, images = _content_parts(message, "content", allow_null=False, allow_images=True)
            builder.user(text, images=images)
        case "assistant":
            calls = [_chat_tool_call(call) for call in message.objects("tool_calls")]
            reasoning = message.string("reasoning_content")
            builder.assistant(
                _text_parts(message, "content", allow_null=True), calls, reasoning=reasoning
            )
        case "tool":
            builder.tool_result(
                message.text("tool_call_id"), _text_parts(message, "content", allow_null=False)
            )
        case "function":
            raise _unsupported(message.where("role"), "function messages are deprecated; use tool")
        case _:
            raise InvalidRequestError(
                f"{message.where('role')}: unknown role {role!r}",
                context={"param": message.where("role")},
            )


def _chat_tool_call(call: JsonObject) -> ToolCall:
    function = call.child("function")
    if function is None:
        raise InvalidRequestError(f"{call.where('function')}: is required")
    arguments = function.string("arguments") or "{}"
    return ToolCall(
        id=call.text("id"),
        name=function.text("name"),
        arguments=parse_arguments(arguments, where=function.where("arguments")),
    )


def _chat_tools(body: JsonObject, builder: ConversationBuilder) -> tuple[bool, str, bool]:
    """Add the request's tools; return whether the model may call them, the choice and strict.

    The choice is ``"auto"``, ``"required"`` or the name of the one function to call. With
    ``tool_choice: "none"`` the tools are still written into the prompt, so the prompt keeps the
    bytes (and the prefix-cache blocks) of the same conversation with ``"auto"``; the model may
    not call them.
    """
    tools = body.objects("tools")
    raw = body.raw("tool_choice")
    choice = "auto"
    if isinstance(raw, dict):
        picked = body.child("tool_choice")
        function = picked.child("function") if picked is not None else None
        if function is None or not function.string("name"):
            raise InvalidRequestError(
                "tool_choice: a named choice is {type: function, function: {name}}",
                context={"param": "tool_choice"},
            )
        choice = function.text("name")
    elif raw == "required":
        choice = "required"
    elif raw not in (None, "auto", "none"):
        raise InvalidRequestError("tool_choice: must be auto, none, required or a function")
    if not tools and choice != "auto":
        raise InvalidRequestError(
            "tool_choice: forces a call but the request has no tools",
            context={"param": "tool_choice"},
        )
    strict = False
    for tool in tools:
        if tool.string("type") != "function":
            raise _unsupported(tool.where("type"), "only function tools are available")
        function = tool.child("function")
        if function is None:
            raise InvalidRequestError(f"{tool.where('function')}: is required")
        strict = strict or function.flag("strict")
        builder.tool(
            ToolSpec(
                name=function.text("name"),
                description=function.string("description"),
                parameters=(function.child("parameters") or JsonObject({})).data,
            )
        )
    if raw == "none":
        return False, "auto", False
    return bool(tools), choice, strict


# -- completions ------------------------------------------------------------------------------


#: What a Completions request without ``max_tokens`` gets: the default of OpenAI's specification.
_DEFAULT_COMPLETION_TOKENS: Final = 16

#: Prompts one request may carry: each is a request of its own to the engine.
_MAX_PROMPTS: Final = 2048


@dataclass(frozen=True, slots=True)
class CompletionRequest:
    """A Completions request, read and checked.

    Attributes:
        model: The model the request names, or ``None``.
        prompts: The prompts, each text or token ids, in request order.
        sampling: The sampling fields, without ``max_tokens`` and ``best_of``.
        max_tokens: The limit on generated tokens; 0 returns none.
        logprobs: Alternatives per token, or ``None`` when the answer carries no logprobs.
        echo: Whether each choice starts with its prompt.
        best_of: Candidates drawn per prompt, of which the best ``n`` are returned.
        stream: Whether to answer with server-sent events.
        include_usage: Whether a stream ends with a usage chunk.
        priority: The queue priority.
        latency: The first-token target and the time limit.
    """

    model: str | None
    prompts: tuple[str | tuple[int, ...], ...]
    sampling: SamplingFields
    max_tokens: int
    logprobs: int | None
    echo: bool
    best_of: int
    stream: bool
    include_usage: bool
    priority: int = 0
    latency: LatencyFields = dataclasses.field(default_factory=LatencyFields)


def parse_completion_request(body: JsonObject) -> CompletionRequest:
    """Read a Completions request.

    Raises:
        InvalidRequestError: For a malformed field, naming it.
        UnsupportedFeatureError: For ``suffix``, structured output, and what a stream cannot carry.
    """
    apply_policy(body, "/v1/completions")
    prompts = _prompts(body)
    stream = body.flag("stream")
    max_tokens = body.integer("max_tokens")
    if max_tokens is None:
        max_tokens = _DEFAULT_COMPLETION_TOKENS
    elif max_tokens < 0:
        raise InvalidRequestError("max_tokens: must be >= 0", context={"param": "max_tokens"})
    logprobs = body.integer("logprobs")
    echo = body.flag("echo")
    return CompletionRequest(
        model=body.string("model"),
        prompts=prompts,
        sampling=read_sampling(
            body,
            "/v1/completions",
            logprobs=logprobs,
            prompt_logprobs=_completion_prompt_logprobs(
                body, prompts=len(prompts), echoed=logprobs if echo else None
            ),
        ),
        max_tokens=max_tokens,
        logprobs=logprobs,
        echo=echo,
        best_of=_best_of(body, stream=stream),
        stream=stream,
        include_usage=_stream_options(body),
        priority=read_priority(body),
        latency=read_latency(body),
    )


def _best_of(body: JsonObject, *, stream: bool) -> int:
    """How many candidates to draw per prompt: ``best_of``, or ``n`` without it."""
    count = body.integer("n")
    if count is None:
        count = 1
    best_of = body.integer("best_of")
    if best_of is None:
        return count
    if best_of < max(count, 1):
        raise InvalidRequestError(
            f"best_of: must be at least n ({max(count, 1)})", context={"param": "best_of"}
        )
    if best_of > count and stream:
        raise _unsupported("best_of", "the best candidates are known only at the end; no stream")
    return best_of


def _completion_prompt_logprobs(
    body: JsonObject, *, prompts: int, echoed: int | None
) -> int | None:
    """Alternatives per prompt token to ask the engine for, or ``None``.

    ``echoed`` is ``logprobs`` of a request with ``echo``: its ``logprobs`` object covers the
    prompt too. Otherwise the ``prompt_logprobs`` extension asks for them.
    """
    asked = _prompt_logprobs(body)
    if echoed is not None:
        if body.flag("stream"):
            raise _unsupported("echo", "the prompt's logprobs are not available with stream")
        if asked is not None:
            raise _unsupported("prompt_logprobs", "echo with logprobs already returns them")
        return echoed
    if asked is not None and prompts > 1:
        raise _unsupported("prompt_logprobs", "only with one prompt; use echo with logprobs")
    return asked


def _is_ids(items: list[object]) -> bool:
    return bool(items) and all(isinstance(i, int) and not isinstance(i, bool) for i in items)


def _prompts(body: JsonObject) -> tuple[str | tuple[int, ...], ...]:
    """``prompt``: a string, an array of token ids, or an array of either."""
    value = body.raw("prompt")
    if isinstance(value, str) and value:
        return (value,)
    if isinstance(value, list):
        items = cast("list[object]", value)
        if _is_ids(items):
            return (tuple(cast("list[int]", items)),)
        if len(items) > _MAX_PROMPTS:
            raise InvalidRequestError(
                f"prompt: at most {_MAX_PROMPTS} prompts per request, got {len(items)}",
                context={"param": "prompt"},
            )
        if items and all(isinstance(item, (str, list)) for item in items):
            return tuple(_one_prompt(item, index) for index, item in enumerate(items))
    raise InvalidRequestError(
        "prompt: must be a non-empty string, an array of token ids, or an array of those",
        context={"param": "prompt"},
    )


def _one_prompt(item: object, index: int) -> str | tuple[int, ...]:
    if isinstance(item, str) and item:
        return item
    if isinstance(item, list) and _is_ids(cast("list[object]", item)):
        return tuple(cast("list[int]", item))
    raise InvalidRequestError(
        f"prompt[{index}]: must be a non-empty string or an array of token ids",
        context={"param": f"prompt[{index}]"},
    )


# -- answers ----------------------------------------------------------------------------------


def chat_finish_reason(finish: FinishEvent) -> str:
    """The OpenAI finish reason of a normal end."""
    if finish.tool_calls:
        return "tool_calls"
    return "length" if finish.reason is FinishReason.LENGTH else "stop"


def chat_logprobs(entries: Sequence[TokenLogprob]) -> dict[str, object]:
    """The ``logprobs`` of a Chat Completions choice: one item per token, with alternatives."""

    def item(text: str, logprob: float) -> dict[str, object]:
        return {"token": text, "logprob": logprob, "bytes": list(text.encode())}

    content: list[dict[str, object]] = []
    for entry in entries:
        names = entry.top_decoded or ("",) * len(entry.top)
        body = item(entry.decoded or "", entry.logprob)
        body["top_logprobs"] = [
            item(name, logprob) for name, (_, logprob) in zip(names, entry.top, strict=True)
        ]
        content.append(body)
    return {"content": content, "refusal": None}


def prompt_logprobs_body(entries: Sequence[TokenLogprob]) -> list[dict[str, object] | None]:
    """The top-level ``prompt_logprobs`` of an answer, in vLLM's shape.

    One item per prompt token: ``None`` for the first (nothing comes before it), then a map from
    token id (as text) to ``{logprob, rank, decoded_token}`` holding the prompt token and its
    alternatives.
    """
    items: list[dict[str, object] | None] = [None]
    for entry in entries:
        names = entry.top_decoded or ("",) * len(entry.top)
        tokens: dict[str, object] = {}
        for rank, (name, (token, logprob)) in enumerate(zip(names, entry.top, strict=True), 1):
            tokens[str(token)] = {"logprob": logprob, "rank": rank, "decoded_token": name}
        tokens[str(entry.token_id)] = {
            "logprob": entry.logprob,
            "rank": entry.rank,
            "decoded_token": entry.decoded or "",
        }
        items.append(tokens)
    return items


def completion_logprobs(
    entries: Sequence[TokenLogprob], offset: int = 0, *, first: str | None = None
) -> dict[str, object]:
    """The legacy ``logprobs`` object of a Completions choice.

    ``top_logprobs`` maps the text of each alternative to its logprob and always holds the token
    itself, so it has up to one entry more than the request asked for. Alternatives with the same
    text share one entry, the likeliest.

    Args:
        entries: The tokens, in order.
        offset: Characters of the choice's text before them.
        first: The text of the prompt's first token, when ``entries`` follow it in an echoed
            prompt. It starts the text and has no logprob (nothing comes before it).
    """
    tokens: list[str] = []
    offsets: list[int] = []
    logprobs: list[float | None] = []
    tops: list[dict[str, float] | None] = []
    if first is not None:
        tokens.append(first)
        offsets.append(0)
        logprobs.append(None)
        tops.append(None)
    for entry in entries:
        text = entry.decoded or ""
        tokens.append(text)
        offsets.append(offset)
        logprobs.append(entry.logprob)
        top: dict[str, float] = {}
        for name, (_, logprob) in zip(
            entry.top_decoded or ("",) * len(entry.top), entry.top, strict=True
        ):
            top.setdefault(name, logprob)
        top.setdefault(text, entry.logprob)
        tops.append(top)
        offset += len(text)
    return {
        "tokens": tokens,
        "token_logprobs": logprobs,
        "top_logprobs": tops,
        "text_offset": offsets,
    }


def openai_usage(usage: UsageEvent | None) -> dict[str, object] | None:
    """The usage object of an answer."""
    if usage is None:
        return None
    details: dict[str, object] = {"reasoning_tokens": usage.reasoning_tokens}
    if usage.accepted_prediction_tokens or usage.rejected_prediction_tokens:
        details["accepted_prediction_tokens"] = usage.accepted_prediction_tokens
        details["rejected_prediction_tokens"] = usage.rejected_prediction_tokens
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": usage.cached_tokens},
        "completion_tokens_details": details,
    }


def chat_message(answer: Collected) -> dict[str, object]:
    """The assistant message of a whole answer."""
    message: dict[str, object] = {"role": "assistant", "content": answer.text or None}
    if answer.reasoning:
        message["reasoning_content"] = answer.reasoning
    if answer.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in answer.tool_calls
        ]
    return message
