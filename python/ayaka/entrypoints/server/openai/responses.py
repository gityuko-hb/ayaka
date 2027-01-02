"""OpenAI Responses: requests to conversations, events to response objects and stream events.

Stateful multi-turn sessions are backed by :mod:`ayaka.entrypoints.server.sessions`:

* Standalone requests default to ``store: false`` (zero retention). Setting ``store: true``, or
  continuing a stored response with ``previous_response_id`` (unless ``store: false`` is passed
  explicitly), keeps the cumulative :class:`~ayaka.entrypoints.conversation.Conversation` in the
  server's session store (in-memory LRU/TTL by default, or opt-in owner-only disk persistence via
  ``--session-dir``).
* ``GET /v1/responses/{response_id}`` retrieves a stored response and
  ``DELETE /v1/responses/{response_id}`` removes it.
* ``conversation`` objects are refused with 400; use ``previous_response_id``.

How the request maps:

* ``instructions`` is the system prompt; ``input`` is a string (one user message) or a list of
  items: messages, ``function_call`` and ``function_call_output``. ``reasoning`` items of earlier
  turns are dropped, as the chat templates of reasoning models do.
* ``tools`` of type ``function`` are offered to the model. The provider's own tools (web search,
  file search, code interpreter...) are left out with an info log line: only the provider can run
  them.
* ``reasoning.effort`` controls request-scoped thinking.
* Sampling reads ``temperature``, ``top_p`` and the extension fields every endpoint shares
  (:mod:`ayaka.entrypoints.wire.sampling`). ``top_logprobs``, or ``include`` naming
  ``message.output_text.logprobs``, adds token logprobs to every ``output_text`` part and delta.

A streamed answer::

    response.created, response.in_progress
    output_item.added (reasoning)     reasoning_text.delta* reasoning_text.done   output_item.done
    output_item.added (message)       content_part.added output_text.delta* output_text.done
                                      content_part.done                            output_item.done
    output_item.added (function_call) function_call_arguments.delta* .done        output_item.done
    response.completed | response.incomplete (max_output_tokens) | response.failed

Every event carries a ``sequence_number``. A keepalive is an SSE comment line.
"""

from __future__ import annotations

import dataclasses
import logging
import secrets
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from aiohttp import web

from ayaka.core.errors import InvalidRequestError, UnsupportedFeatureError
from ayaka.core.types import FinishReason
from ayaka.entrypoints.conversation import (
    PART_SEPARATOR,
    Conversation,
    ConversationBuilder,
    ErrorEvent,
    FinishEvent,
    OutputRequest,
    ReasoningDelta,
    TextDelta,
    TokenLogprobs,
    ToolCall,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
    ToolSpec,
    Turn,
    UsageEvent,
    parse_arguments,
)
from ayaka.entrypoints.parsers.parameters import ToolSchemas
from ayaka.entrypoints.render.reasoning import ThinkingRequest, parse_reasoning_effort
from ayaka.entrypoints.render.selection import RenderRequest
from ayaka.entrypoints.server.compaction import CompactionConfig
from ayaka.entrypoints.server.failures import responses_code
from ayaka.entrypoints.server.http import read_body
from ayaka.entrypoints.server.openai.protocol import chat_logprobs, response_format
from ayaka.entrypoints.server.serving import REQUEST_ID, SERVING
from ayaka.entrypoints.server.sessions import SessionRecord
from ayaka.entrypoints.server.stream import KEEPALIVE_COMMENT, sse_json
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
    from collections.abc import Callable, Sequence

    from ayaka.core.multimodal import ImageInput
    from ayaka.core.outputs import TokenLogprob
    from ayaka.entrypoints.conversation import Collected, OutputEvent

__all__ = [
    "ResponsesRequest",
    "ResponsesStreamEncoder",
    "create_response",
    "delete_response",
    "get_response",
    "parse_responses_request",
    "response_body",
    "response_output",
]

_LOG = logging.getLogger("ayaka.serve")


def _unsupported(field: str, why: str) -> UnsupportedFeatureError:
    return UnsupportedFeatureError(
        f"{field}: {why}", context={"features": (field,), "param": field}
    )


def _invalid(field: str, why: str) -> InvalidRequestError:
    return InvalidRequestError(f"{field}: {why}", context={"param": field})


# -- reading ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ResponsesRequest:
    """A Responses request, read and checked.

    Attributes:
        model: The model the client asked for.
        conversation: The instructions, input items and tools.
        sampling: The sampling fields, without ``max_tokens``: the server builds them once
            it has capped ``max_tokens`` by the room the prompt leaves.
        max_tokens: ``max_output_tokens``, or ``None``.
        stream: Whether to answer with server-sent events.
        tools: Whether the model may call the tools.
        parallel_tool_calls: Whether it may call several in one answer.
        echo: Request fields echoed in the response object.
        output: The shape the answer must have (``text.format``, ``tool_choice``, ``strict``).
    """

    model: str | None
    conversation: Conversation
    sampling: SamplingFields
    max_tokens: int | None
    stream: bool
    tools: bool
    parallel_tool_calls: bool
    echo: dict[str, object]
    output: OutputRequest = dataclasses.field(default_factory=OutputRequest)
    truncation: Literal["disabled", "auto"] = "disabled"
    thinking: ThinkingRequest = dataclasses.field(default_factory=ThinkingRequest)
    named_tool_choice: bool = False
    priority: int = 0
    latency: LatencyFields = dataclasses.field(default_factory=LatencyFields)
    previous_response_id: str | None = None
    store: bool = False
    has_instructions: bool = False
    has_tools: bool = False


def parse_responses_request(body: JsonObject) -> ResponsesRequest:
    """Read a Responses request.

    Raises:
        InvalidRequestError: For a malformed field.
        UnsupportedFeatureError: For a field that would change the answer and is not available.
    """
    apply_policy(body, "/v1/responses")
    previous_response_id = body.string("previous_response_id")
    if body.has("previous_response_id") and not previous_response_id:
        raise _invalid("previous_response_id", "must be a non-empty response id")
    # Standalone requests default to zero retention; chained requests store by default so the
    # agent can advance to the next turn without passing store: true on every call.
    store = body.flag("store") if body.has("store") else previous_response_id is not None
    if body.has("n") and body.raw("n") != 1:
        raise _unsupported("n", "the Responses API returns one answer; use Chat Completions")
    raw_truncation = body.string("truncation")
    if raw_truncation not in (None, "disabled", "auto"):
        raise _unsupported("truncation", "must be disabled or auto")
    truncation: Literal["disabled", "auto"] = "auto" if raw_truncation == "auto" else "disabled"
    text = body.child("text")
    text_format = text.child("format") if text is not None else None
    response, schema = response_format(text_format, "text.format")
    reasoning = body.child("reasoning")
    thinking = _parse_responses_thinking(reasoning)

    builder = ConversationBuilder()
    instructions = body.string("instructions")
    has_instructions = instructions is not None
    if instructions:
        builder.system(instructions)
    _input(body, builder)
    has_tools = body.has("tools")
    tools, choice, constrained, strict = _tools(
        body,
        builder,
        allow_deferred=previous_response_id is not None and not has_tools,
    )
    max_tokens = body.integer("max_output_tokens")
    echo: dict[str, object] = {
        "instructions": instructions,
        "max_output_tokens": max_tokens,
        "parallel_tool_calls": body.flag("parallel_tool_calls", default=True),
        "reasoning": {
            "effort": reasoning.string("effort") if reasoning is not None else None,
            "summary": None,
        },
        "temperature": body.number("temperature"),
        "top_p": body.number("top_p"),
        "tool_choice": choice,
        "tools": body.array("tools") or [],
        "metadata": body.raw("metadata") or {},
    }
    return ResponsesRequest(
        model=body.string("model"),
        conversation=builder.build(),
        sampling=read_sampling(body, "/v1/responses", logprobs=_logprobs(body)),
        max_tokens=max_tokens,
        stream=body.flag("stream"),
        tools=tools,
        parallel_tool_calls=body.flag("parallel_tool_calls", default=True),
        echo=echo,
        output=OutputRequest(
            response=response, schema=schema, tool_choice=constrained, strict=strict
        ),
        truncation=truncation,
        thinking=thinking,
        named_tool_choice=constrained not in ("auto", "required"),
        priority=read_priority(body),
        latency=read_latency(body),
        previous_response_id=previous_response_id,
        store=store,
        has_instructions=has_instructions,
        has_tools=has_tools,
    )


#: The ``include`` value that asks for the logprobs of the answer's tokens.
_LOGPROBS_INCLUDE = "message.output_text.logprobs"


def _logprobs(body: JsonObject) -> int | None:
    """Alternatives per token the request asks for: ``top_logprobs``, 0 with only ``include``."""
    top = body.integer("top_logprobs")
    include = body.array("include") or []
    if top is None and _LOGPROBS_INCLUDE in include:
        return 0
    return top


def _parse_responses_thinking(reasoning: JsonObject | None) -> ThinkingRequest:
    if reasoning is None:
        return ThinkingRequest()
    effort_raw = reasoning.string("effort")
    effort = None
    if effort_raw is not None:
        try:
            effort = parse_reasoning_effort(effort_raw, where=reasoning.where("effort"))
        except ValueError as exc:
            raise _invalid(reasoning.where("effort"), str(exc)) from exc
    enabled = reasoning.flag("enabled") if reasoning.has("enabled") else None
    return ThinkingRequest(enabled=enabled, effort=effort)


def _input(body: JsonObject, builder: ConversationBuilder) -> None:
    value = body.raw("input")
    if isinstance(value, str):
        if not value:
            raise _invalid("input", "must not be empty")
        builder.user(value)
        return
    items = body.objects("input")
    if not items:
        raise _invalid("input", "must be a string or a non-empty array of items")
    for item in items:
        _item(item, builder)


def _item(item: JsonObject, builder: ConversationBuilder) -> None:
    kind = item.string("type") or ("message" if item.has("role") else None)
    match kind:
        case "message":
            role = item.text("role")
            text, images = _content_with_images(item, allow_images=(role == "user"))
            match role:
                case "user":
                    builder.user(text, images=images)
                case "system" | "developer":
                    builder.system(text)
                case "assistant":
                    builder.assistant(text)
                case _:
                    raise _invalid(item.where("role"), f"unknown role {role!r}")
        case "function_call":
            arguments = item.string("arguments") or "{}"
            builder.tool_call(
                ToolCall(
                    item.text("call_id"),
                    item.text("name"),
                    parse_arguments(arguments, where=item.where("arguments")),
                )
            )
        case "function_call_output":
            output = item.raw("output")
            text = output if isinstance(output, str) else _parts(output, item.where("output"))
            builder.tool_result(item.text("call_id"), text)
        case "reasoning":
            return
        case "item_reference":
            raise _invalid(item.where("type"), "this server keeps no items; send the item itself")
        case _:
            raise _unsupported(item.where("type"), f"input items of type {kind!r}")


def _content_with_images(
    item: JsonObject, *, allow_images: bool
) -> tuple[str, tuple[ImageInput, ...]]:
    content = item.raw("content")
    if isinstance(content, str):
        return content, ()
    return _parts_with_images(content, item.where("content"), allow_images=allow_images)


def _parts_with_images(
    value: object, where: str, *, allow_images: bool
) -> tuple[str, tuple[ImageInput, ...]]:
    if not isinstance(value, list):
        raise _invalid(where, "must be a string or an array of content parts")
    texts: list[str] = []
    images: list[ImageInput] = []
    for i, entry in enumerate(cast("list[object]", value)):
        part = JsonObject.of(entry, f"{where}[{i}]")
        kind = part.string("type")
        if kind in ("input_text", "output_text", "text"):
            texts.append(part.text("text"))
        elif kind == "refusal":
            texts.append(part.text("refusal"))
        elif kind == "input_image":
            if not allow_images:
                raise _invalid(part.where("type"), "images are supported on user messages only")
            raw_url = part.raw("image_url")
            if isinstance(raw_url, dict):
                child = part.child("image_url")
                assert child is not None  # noqa: S101  # dict check above
                url = child.text("url")
                url_where = child.where("url")
            elif isinstance(raw_url, str):
                url = raw_url
                url_where = part.where("image_url")
            else:
                raise _invalid(part.where("image_url"), "must be a data URL string")
            images.append(decode_data_url_image(url, where=url_where))
        elif kind in ("input_file", "input_audio"):
            raise _unsupported(part.where("type"), f"{kind} needs a model that reads it")
        else:
            raise _unsupported(part.where("type"), f"content parts of type {kind!r}")
    return PART_SEPARATOR.join(texts), tuple(images)


def _parts(value: object, where: str) -> str:
    text, _ = _parts_with_images(value, where, allow_images=False)
    return text


def _tools(
    body: JsonObject, builder: ConversationBuilder, *, allow_deferred: bool = False
) -> tuple[bool, object, str, bool]:
    """Add the function tools; return ``(offered, echoed choice, constrained choice, strict)``.

    The constrained choice is ``"auto"``, ``"required"`` or the one function's name. Only an
    explicit ``strict: true`` constrains the arguments to the schema: a tool's schema may use
    something the grammar compiler refuses, and a default must not fail the request. With
    ``tool_choice: "none"`` the tools are still written into the prompt, so it keeps the
    prefix-cache blocks of the same conversation with ``"auto"``; the model may not call them.
    """
    choice: object = body.raw("tool_choice") or "auto"
    echoed = choice
    constrained = "auto"
    if isinstance(choice, dict):
        picked = body.child("tool_choice")
        if picked is None or picked.string("type") != "function" or not picked.string("name"):
            raise _invalid("tool_choice", "a named choice is {type: function, name}")
        constrained = picked.text("name")
    elif choice == "required":
        constrained = "required"
    elif choice not in ("auto", "none"):
        raise _invalid("tool_choice", "must be auto, none, required or a tool")
    tools = body.objects("tools")
    offered = False
    strict = False
    tool_names: set[str] = set()
    for tool in tools:
        if tool.string("type") != "function":
            _LOG.info("leaving out tool of type %r: only its provider can run it", tool.raw("type"))
            continue
        strict = strict or tool.flag("strict")
        name = tool.text("name")
        parameters = tool.child("parameters") or JsonObject({})
        builder.tool(ToolSpec(name, tool.string("description"), parameters.data))
        tool_names.add(name)
        offered = True
    if not offered and constrained != "auto":
        if not allow_deferred:
            raise _invalid("tool_choice", "forces a call but the request has no function tools")
    elif offered and constrained not in ("auto", "required") and constrained not in tool_names:
        raise _invalid("tool_choice", f"names {constrained!r}, which is not among the tools")
    if choice == "none":
        return False, echoed, "auto", False
    return offered, echoed, constrained, strict


# -- answers ----------------------------------------------------------------------------------

type _Status = Literal["in_progress", "completed", "incomplete", "failed"]


def _usage(usage: UsageEvent | None) -> dict[str, object] | None:
    if usage is None:
        return None
    return {
        "input_tokens": usage.prompt_tokens,
        # cache_write_tokens: the prompt tokens registered in the prefix cache (the field is
        # required by the current openai client library).
        "input_tokens_details": {
            "cached_tokens": usage.cached_tokens,
            "cache_write_tokens": usage.cache_written_tokens,
        },
        "output_tokens": usage.completion_tokens,
        "output_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
    }


@dataclass(slots=True)
class _Snapshot:
    """What the response object says, built up as the answer goes."""

    id: str
    created: int
    model: str
    echo: dict[str, object]
    status: _Status = "in_progress"
    output: list[dict[str, object]] | None = None
    usage: UsageEvent | None = None
    error: ErrorEvent | None = None
    incomplete: bool = False
    truncation: Literal["disabled", "auto"] = "disabled"
    previous_response_id: str | None = None
    store: bool = False

    def render(self) -> dict[str, object]:
        return {
            "id": self.id,
            "object": "response",
            "created_at": self.created,
            "status": self.status,
            "model": self.model,
            "output": list(self.output or []),
            "error": None
            if self.error is None
            else {"code": responses_code(self.error.code), "message": self.error.message},
            "incomplete_details": {"reason": "max_output_tokens"} if self.incomplete else None,
            "previous_response_id": self.previous_response_id,
            "store": self.store,
            "text": {"format": {"type": "text"}},
            "truncation": self.truncation,
            "usage": _usage(self.usage),
            **self.echo,
        }


def _finish_status(finish: FinishEvent) -> tuple[_Status, bool]:
    if finish.reason is FinishReason.LENGTH and not finish.tool_calls:
        return "incomplete", True
    return "completed", False


def _reasoning_item(item_id: str, text: str) -> dict[str, object]:
    return {
        "id": item_id,
        "type": "reasoning",
        "summary": [],
        "content": [{"type": "reasoning_text", "text": text}],
    }


def _logprob_items(entries: Sequence[TokenLogprob]) -> list[object]:
    """Token logprobs in the Responses shape, which is Chat Completions' ``content`` list."""
    content = chat_logprobs(entries)["content"]
    return list(cast("list[object]", content))


def _text_part(text: str, logprobs: Sequence[object] = ()) -> dict[str, object]:
    return {"type": "output_text", "text": text, "annotations": [], "logprobs": list(logprobs)}


def _message_item(
    item_id: str, text: str, status: str, logprobs: Sequence[object] = ()
) -> dict[str, object]:
    content = [_text_part(text, logprobs)] if status == "completed" else []
    return {
        "id": item_id,
        "type": "message",
        "status": status,
        "role": "assistant",
        "content": content,
    }


def _call_item(
    item_id: str, call_id: str, name: str, arguments: str, status: str
) -> dict[str, object]:
    return {
        "id": item_id,
        "type": "function_call",
        "status": status,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }


def response_output(answer: Collected, public_id: str) -> list[dict[str, object]]:
    """The output items of a whole answer: reasoning, then the message, then the calls.

    Token logprobs, when the request asked for them, go to the message's ``output_text`` part.
    """
    items: list[dict[str, object]] = []
    if answer.reasoning:
        items.append(_reasoning_item(f"rs_{public_id}_0", answer.reasoning))
    if answer.text:
        logprobs = _logprob_items(answer.logprobs)
        items.append(_message_item(f"msg_{public_id}_0", answer.text, "completed", logprobs))
    for i, call in enumerate(answer.tool_calls):
        items.append(
            _call_item(f"fc_{public_id}_{i}", call.id, call.name, call.arguments, "completed")
        )
    return items


def response_body(snapshot: _Snapshot, answer: Collected, public_id: str) -> dict[str, object]:
    """The ``response`` object of a whole answer, from the snapshot it started as."""
    finish = answer.finish
    assert finish is not None  # noqa: S101  # collecting raises on an error
    snapshot.status, snapshot.incomplete = _finish_status(finish)
    snapshot.output, snapshot.usage = response_output(answer, public_id), answer.usage
    return snapshot.render()


class ResponsesStreamEncoder:
    """Responses events for one answer.

    Args:
        snapshot: The response object as it starts.
        public_id: The hex id used to name items.
    """

    def __init__(
        self,
        snapshot: _Snapshot,
        public_id: str,
        *,
        on_complete: Callable[[dict[str, object], Turn | None], bool] | None = None,
    ) -> None:
        self._snapshot = snapshot
        self._public = public_id
        self._on_complete = on_complete
        self._sequence = 0
        self._output: list[dict[str, object]] = []
        self._open: Literal["reasoning", "message"] | None = None
        self._texts: list[str] = []  # the open item's text, joined when it closes
        self._item_id = ""
        self._calls: dict[int, tuple[int, dict[str, object]]] = {}  # index -> output index, item
        self._arguments: dict[int, list[str]] = {}  # index -> the open call's argument pieces
        # Token logprobs follow the text of their step: with a message open they go out at once
        # on an output_text delta of no text; before the message opens (a reasoning block) they
        # wait for its first delta. The done event and the part carry every one of the message's.
        self._pending_logprobs: list[object] = []
        self._message_logprobs: list[object] = []
        self.final_response: dict[str, object] | None = None

    def assistant_turn(self) -> Turn | None:
        """Build the assistant :class:`Turn` represented by the completed output items."""
        return _assistant_turn_from_items(self._output)

    def _event(self, kind: str, **fields: object) -> bytes:
        payload: dict[str, object] = {"type": kind, "sequence_number": self._sequence, **fields}
        self._sequence += 1
        return sse_json(payload, event=kind)

    def _response(self) -> dict[str, object]:
        for index, (_, item) in self._calls.items():  # an open call shows what it has so far
            item["arguments"] = "".join(self._arguments[index])
        self._snapshot.output = self._output
        return self._snapshot.render()

    def start(self) -> bytes:
        return self._event("response.created", response=self._response()) + self._event(
            "response.in_progress", response=self._response()
        )

    def encode(self, event: OutputEvent) -> bytes:
        match event:
            case TextDelta(text):
                return self._delta("message", text)
            case ReasoningDelta(text):
                return self._delta("reasoning", text)
            case ToolCallStart(index, call_id, name):
                frames = self._close()
                position = len(self._output)
                item = _call_item(f"fc_{self._public}_{index}", call_id, name, "", "in_progress")
                self._calls[index] = (position, item)
                self._arguments[index] = []
                self._output.append(item)
                return frames + self._event(
                    "response.output_item.added", output_index=position, item=dict(item)
                )
            case ToolCallDelta(index, arguments):
                position, item = self._calls[index]
                self._arguments[index].append(arguments)
                return self._event(
                    "response.function_call_arguments.delta",
                    item_id=item["id"],
                    output_index=position,
                    delta=arguments,
                )
            case ToolCallEnd(index):
                position, item = self._calls.pop(index)
                item["arguments"] = "".join(self._arguments.pop(index))
                item["status"] = "completed"
                return self._event(
                    "response.function_call_arguments.done",
                    item_id=item["id"],
                    output_index=position,
                    name=item["name"],
                    arguments=item["arguments"],
                ) + self._event("response.output_item.done", output_index=position, item=item)
            case TokenLogprobs(entries):
                if self._open == "reasoning":
                    return b""
                self._pending_logprobs += _logprob_items(entries)
                return self._delta("message", "") if self._open == "message" else b""
            case UsageEvent():
                self._snapshot.usage = event
                return b""
            case FinishEvent():
                frames = self._close()
                status, incomplete = _finish_status(event)
                self._snapshot.status, self._snapshot.incomplete = status, incomplete
                kind = "response.completed" if status == "completed" else "response.incomplete"
                rendered = self._response()
                if self._on_complete is not None and not self._on_complete(
                    rendered, self.assistant_turn()
                ):
                    self._snapshot.store = False
                    rendered = self._response()
                self.final_response = rendered
                return frames + self._event(kind, response=rendered)
            case ErrorEvent():
                self._snapshot.status, self._snapshot.error = "failed", event
                return self._event("response.failed", response=self._response())
            case _:
                return b""

    def keepalive(self) -> bytes:
        return KEEPALIVE_COMMENT

    def end(self) -> bytes:
        return b""

    # -- items -------------------------------------------------------------------------------

    def _delta(self, kind: Literal["reasoning", "message"], text: str) -> bytes:
        frames = b""
        position = len(self._output) - (1 if self._open == kind else 0)
        if self._open != kind:
            frames += self._close()
            position = len(self._output)
            count = sum(1 for item in self._output if item["type"] == kind)
            prefix = "rs" if kind == "reasoning" else "msg"
            self._item_id = f"{prefix}_{self._public}_{count}"
            self._open = kind
            self._texts.clear()
            self._message_logprobs = []
            item: dict[str, object] = (
                {"id": self._item_id, "type": "reasoning", "summary": [], "content": []}
                if kind == "reasoning"
                else _message_item(self._item_id, "", "in_progress")
            )
            self._output.append(item)
            frames += self._event("response.output_item.added", output_index=position, item=item)
            if kind == "message":
                frames += self._event(
                    "response.content_part.added",
                    item_id=self._item_id,
                    output_index=position,
                    content_index=0,
                    part=_text_part(""),
                )
        self._texts.append(text)
        if kind == "reasoning":
            return frames + self._event(
                "response.reasoning_text.delta",
                item_id=self._item_id,
                output_index=position,
                content_index=0,
                delta=text,
            )
        logprobs, self._pending_logprobs = self._pending_logprobs, []
        self._message_logprobs += logprobs
        return frames + self._event(
            "response.output_text.delta",
            item_id=self._item_id,
            output_index=position,
            content_index=0,
            delta=text,
            logprobs=logprobs,
        )

    def _close(self) -> bytes:
        if self._open is None:
            return b""
        position = len(self._output) - 1
        text, item_id = "".join(self._texts), self._item_id
        if self._open == "reasoning":
            item = _reasoning_item(item_id, text)
            frames = self._event(
                "response.reasoning_text.done",
                item_id=item_id,
                output_index=position,
                content_index=0,
                text=text,
            )
        else:
            logprobs = self._message_logprobs + self._pending_logprobs
            self._pending_logprobs = []
            item = _message_item(item_id, text, "completed", logprobs)
            frames = self._event(
                "response.output_text.done",
                item_id=item_id,
                output_index=position,
                content_index=0,
                text=text,
                logprobs=logprobs,
            ) + self._event(
                "response.content_part.done",
                item_id=item_id,
                output_index=position,
                content_index=0,
                part=_text_part(text, logprobs),
            )
        self._output[position] = item
        self._open = None
        return frames + self._event("response.output_item.done", output_index=position, item=item)


# -- stateful session helpers -----------------------------------------------------------------


def _merge_prior_conversation(
    prior: Conversation, incoming: ResponsesRequest
) -> tuple[Conversation, bool]:
    """Append ``incoming`` turns onto ``prior`` while preserving exact prefix layout."""
    system = incoming.conversation.system if incoming.has_instructions else prior.system
    tools = incoming.conversation.tools if incoming.has_tools else prior.tools
    call_names: dict[str, str] = {}
    for turn in prior.turns:
        for call in turn.tool_calls:
            call_names[call.id] = call.name
    repaired_turns: list[Turn] = []
    if not incoming.has_instructions and incoming.conversation.system is not None:
        # A leading system/developer item in ``input`` landed on ``incoming.conversation.system``;
        # preserve it as a turn so continuing a session never silently drops developer messages.
        repaired_turns.append(Turn(role="system", text=incoming.conversation.system))
    for turn in incoming.conversation.turns:
        if turn.role == "tool" and turn.name is None and turn.tool_call_id in call_names:
            repaired_turns.append(dataclasses.replace(turn, name=call_names[turn.tool_call_id]))
        else:
            repaired_turns.append(turn)
    merged = Conversation(
        system=system,
        turns=(*prior.turns, *repaired_turns),
        tools=tools,
    )
    tools_offered = incoming.tools or (
        not incoming.has_tools and bool(tools) and incoming.echo.get("tool_choice") != "none"
    )
    return merged, tools_offered


def _assistant_turn_from_items(items: Sequence[dict[str, object]]) -> Turn | None:
    texts: list[str] = []
    calls: list[ToolCall] = []
    for item in items:
        kind = item.get("type")
        if kind == "message":
            content = item.get("content")
            if isinstance(content, list):
                for part in cast("list[object]", content):
                    if isinstance(part, dict):
                        part_dict = cast("dict[str, object]", part)
                        text = part_dict.get("text")
                        if isinstance(text, str) and text:
                            texts.append(text)
        elif kind == "function_call":
            call_id = item.get("call_id")
            name = item.get("name")
            raw_args = item.get("arguments")
            if isinstance(call_id, str) and isinstance(name, str):
                try:
                    parsed = parse_arguments(
                        raw_args if isinstance(raw_args, str) else "{}",
                        where="function_call.arguments",
                    )
                except InvalidRequestError:
                    parsed = {}
                calls.append(ToolCall(call_id, name, parsed))
    joined = PART_SEPARATOR.join(texts)
    if not joined and not calls:
        return None
    return Turn(role="assistant", text=joined, tool_calls=tuple(calls))


def _inherited_strict(prior_tools: list[object]) -> bool:
    return any(
        isinstance(item, dict)
        and cast("dict[str, object]", item).get("type") == "function"
        and bool(cast("dict[str, object]", item).get("strict"))
        for item in prior_tools
    )


def _echo_tools_from_specs(tools: Sequence[ToolSpec]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for tool in tools:
        entry: dict[str, object] = {"type": "function", "name": tool.name}
        if tool.description is not None:
            entry["description"] = tool.description
        entry["parameters"] = dict(tool.parameters)
        result.append(entry)
    return result


def _append_assistant_turn(conversation: Conversation, turn: Turn | None) -> Conversation:
    if turn is None:
        return conversation
    return Conversation(
        system=conversation.system,
        turns=(*conversation.turns, turn),
        tools=conversation.tools,
    )


# -- the handlers -----------------------------------------------------------------------------


async def create_response(request: web.Request) -> web.StreamResponse:
    """``POST /v1/responses``."""
    serving = request.app[SERVING]
    responses = parse_responses_request(await read_body(request))
    serving.check_model(responses.model)
    base_conversation = responses.conversation
    tools_enabled = responses.tools
    output = responses.output
    echo = dict(responses.echo)
    if responses.previous_response_id is not None:
        prior = serving.sessions.get(responses.previous_response_id)
        if prior is None:
            raise _invalid(
                "previous_response_id",
                f"unknown or expired response {responses.previous_response_id!r}",
            )
        if prior.model != serving.model_name:
            raise _invalid(
                "previous_response_id",
                f"response belongs to model {prior.model!r}, not {serving.model_name!r}",
            )
        base_conversation, tools_enabled = _merge_prior_conversation(prior.conversation, responses)
        if output.tool_choice != "auto":
            if not base_conversation.tools:
                raise _invalid("tool_choice", "forces a call but the request has no function tools")
            if responses.named_tool_choice and not any(
                tool.name == output.tool_choice for tool in base_conversation.tools
            ):
                raise _invalid(
                    "tool_choice",
                    f"names {output.tool_choice!r}, which is not among the tools",
                )
        # Keep echoed instructions/tools aligned with inherited session state when omitted.
        if not responses.has_instructions:
            if "instructions" in prior.response_body:
                echo["instructions"] = prior.response_body["instructions"]
            elif prior.conversation.system is not None:
                echo["instructions"] = prior.conversation.system
        if not responses.has_tools:
            raw_prior_tools = prior.response_body.get("tools")
            prior_tools = (
                list(cast("list[object]", raw_prior_tools))
                if isinstance(raw_prior_tools, list)
                else None
            )
            if prior_tools is not None:
                echo["tools"] = prior_tools
            elif base_conversation.tools:
                echo["tools"] = _echo_tools_from_specs(base_conversation.tools)
            if tools_enabled and prior_tools is not None:
                output = dataclasses.replace(output, strict=_inherited_strict(prior_tools))
    conversation = serving.normalized(
        base_conversation, request.headers, request_id=request[REQUEST_ID]
    )
    is_stateful = responses.store or responses.previous_response_id is not None
    rendered = await serving.render_chat(
        RenderRequest(
            conversation=conversation,
            thinking=responses.thinking,
            named_tool_choice=responses.named_tool_choice,
        ),
        max_tokens=responses.max_tokens,
        truncate=responses.truncation == "auto",
        protocol="openai",
        compaction=CompactionConfig() if is_stateful else None,
    )
    if rendered.conversation is not None:
        conversation = rendered.conversation
    prompt = rendered.token_ids
    sampling = responses.sampling.build(serving.output_tokens(len(prompt), responses.max_tokens))
    public_id = request[REQUEST_ID]
    # Stored session ids stay independent of INFO-logged request ids.
    response_id = f"resp_{secrets.token_hex(16)}" if responses.store else f"resp_{public_id}"
    generation = await serving.start(
        prompt,
        sampling,
        public_id=public_id,
        tools=tools_enabled,
        tools_in_prompt=bool(conversation.tools),
        parallel_tool_calls=responses.parallel_tool_calls,
        structured=serving.constraint(
            output,
            conversation,
            tools=tools_enabled,
            parallel_tool_calls=responses.parallel_tool_calls,
            rendered=rendered,
        ),
        reasoning_budget=serving.reasoning_budget(responses.thinking, rendered=rendered),
        images=conversation.images,
        image_spans=rendered.image_spans,
        rendered=rendered,
        tool_schemas=ToolSchemas.from_tools(conversation.tools) if conversation.tools else None,
        priority=responses.priority,
        latency=responses.latency,
    )
    created = int(time.time())
    snapshot = _Snapshot(
        response_id,
        created,
        serving.model_name,
        echo,
        truncation=responses.truncation,
        previous_response_id=responses.previous_response_id,
        store=responses.store,
    )

    def _persist(body: dict[str, object], assistant_turn: Turn | None) -> bool:
        stored_conv = _append_assistant_turn(conversation, assistant_turn)
        try:
            return serving.sessions.put(
                SessionRecord.build(
                    response_id=response_id,
                    previous_response_id=responses.previous_response_id,
                    model=serving.model_name,
                    conversation=stored_conv,
                    response_body=body,
                    prompt_tokens=len(prompt),
                    created_at=time.time(),
                    ttl_seconds=serving.sessions.ttl_seconds,
                )
            )
        except OSError:
            _LOG.warning("failed to persist session %s", response_id, exc_info=True)
            return False

    try:
        if responses.stream:
            encoder = ResponsesStreamEncoder(
                snapshot,
                public_id,
                on_complete=_persist if responses.store else None,
            )
            return await serving.stream(request, generation, encoder)
        answer = await serving.collect(generation)
        body = response_body(snapshot, answer, public_id)
        if responses.store:
            output_items = cast("list[dict[str, object]]", body["output"])
            if not _persist(body, _assistant_turn_from_items(output_items)):
                body["store"] = False
        return web.json_response(body)
    finally:
        serving.finish(generation)


async def get_response(request: web.Request) -> web.Response:
    """``GET /v1/responses/{response_id}``."""
    serving = request.app[SERVING]
    response_id = request.match_info["response_id"]
    record = serving.sessions.get(response_id)
    if record is None:
        raise web.HTTPNotFound(text=f"response {response_id!r} not found")
    return web.json_response(dict(record.response_body))


async def delete_response(request: web.Request) -> web.Response:
    """``DELETE /v1/responses/{response_id}``."""
    serving = request.app[SERVING]
    response_id = request.match_info["response_id"]
    if not serving.sessions.delete(response_id):
        raise web.HTTPNotFound(text=f"response {response_id!r} not found")
    return web.json_response({"id": response_id, "object": "response.deleted", "deleted": True})
