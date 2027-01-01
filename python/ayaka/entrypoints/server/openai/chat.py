"""OpenAI Chat Completions and Completions: requests to conversations, events to answers.

A streamed chat answer::

    {"choices": [{"delta": {"role": "assistant", "content": ""}}]}         first chunk
    {"choices": [{"delta": {"reasoning_content": "..."}}]}                  reasoning
    {"choices": [{"delta": {"content": "..."}}]}                            text
    {"choices": [{"delta": {"tool_calls": [{"index", "id", "function": {"name", ...}}]}}]}
    {"choices": [{"delta": {"tool_calls": [{"index", "function": {"arguments": ...}}]}}]}
    {"choices": [{"delta": {}, "finish_reason": "stop" | "length" | "tool_calls"}]}
    {"choices": [], "usage": {...}}                                         with include_usage
    [DONE]

An error after the stream started is one ``{"error": {...}}`` chunk, then ``[DONE]``. A keepalive
is an SSE comment line.

With ``n > 1`` every chunk names its choice: each choice gets its role chunk, its deltas and its
own finish chunk, and the usage chunk (with ``include_usage``) counts the prompt once and the
tokens of every choice.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from aiohttp import web

from ayaka.core.types import FinishReason
from ayaka.entrypoints.conversation import (
    ChoiceEvent,
    ErrorEvent,
    FinishEvent,
    ReasoningDelta,
    TextDelta,
    TokenLogprobs,
    ToolCallDelta,
    ToolCallStart,
    UsageEvent,
)
from ayaka.entrypoints.parsers.parameters import ToolSchemas
from ayaka.entrypoints.render.selection import RenderRequest
from ayaka.entrypoints.server.failures import failure_for_event
from ayaka.entrypoints.server.http import read_body
from ayaka.entrypoints.server.openai.protocol import (
    chat_finish_reason,
    chat_logprobs,
    chat_message,
    completion_logprobs,
    openai_error,
    openai_usage,
    parse_chat_request,
    parse_completion_request,
    prompt_logprobs_body,
)
from ayaka.entrypoints.server.serving import REQUEST_ID, SERVING
from ayaka.entrypoints.server.stream import KEEPALIVE_COMMENT, sse_json

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.core.outputs import TokenLogprob
    from ayaka.core.params import SamplingParams
    from ayaka.entrypoints.conversation import Collected, OutputEvent
    from ayaka.entrypoints.server.openai.protocol import CompletionRequest
    from ayaka.entrypoints.server.serving import Generation, Serving

__all__ = [
    "ChatStreamEncoder",
    "CompletionStreamEncoder",
    "EchoedPrompt",
    "chat_completion_body",
    "completion_body",
    "create_chat_completion",
    "create_completion",
]

_DONE: Final = b"data: [DONE]\n\n"


@dataclass(frozen=True, slots=True)
class _Meta:
    id: str
    created: int
    model: str


class ChatStreamEncoder:
    """Chat Completions chunks for one answer of ``choices`` choices."""

    def __init__(self, meta: _Meta, *, include_usage: bool, choices: int = 1) -> None:
        self._meta = meta
        self._include_usage = include_usage
        self._choices = choices
        self._usage: UsageEvent | None = None

    def _chunk(
        self,
        delta: dict[str, object],
        finish: str | None = None,
        index: int = 0,
        logprobs: dict[str, object] | None = None,
    ) -> bytes:
        return sse_json(
            {
                "id": self._meta.id,
                "object": "chat.completion.chunk",
                "created": self._meta.created,
                "model": self._meta.model,
                "system_fingerprint": None,
                "choices": [
                    {"index": index, "delta": delta, "logprobs": logprobs, "finish_reason": finish}
                ],
            }
        )

    def _usage_chunk(self) -> bytes:
        return sse_json(
            {
                "id": self._meta.id,
                "object": "chat.completion.chunk",
                "created": self._meta.created,
                "model": self._meta.model,
                "choices": [],
                "usage": openai_usage(self._usage),
            }
        )

    def start(self) -> bytes:
        return b"".join(
            self._chunk({"role": "assistant", "content": ""}, index=index)
            for index in range(self._choices)
        )

    def encode(self, event: OutputEvent) -> bytes:
        match event:
            case ChoiceEvent(index, inner):
                return self._choice(inner, index)
            case UsageEvent():
                self._usage = event
                return b""
            case FinishEvent() if self._choices > 1:
                # Every choice already sent its own finish chunk.
                return self._usage_chunk() if self._include_usage else b""
            case FinishEvent():
                frames = self._chunk({}, chat_finish_reason(event))
                return frames + (self._usage_chunk() if self._include_usage else b"")
            case ErrorEvent():
                return _error_chunk(event, self._meta.id)
            case _:
                return self._choice(event, 0)

    def _choice(self, event: OutputEvent, index: int) -> bytes:
        match event:
            case TextDelta(text):
                return self._chunk({"content": text}, index=index)
            case ReasoningDelta(text):
                return self._chunk({"reasoning_content": text}, index=index)
            case ToolCallStart(call, call_id, name):
                piece = {
                    "index": call,
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": ""},
                }
                return self._chunk({"tool_calls": [piece]}, index=index)
            case ToolCallDelta(call, arguments):
                piece = {"index": call, "function": {"arguments": arguments}}
                return self._chunk({"tool_calls": [piece]}, index=index)
            case FinishEvent():
                return self._chunk({}, chat_finish_reason(event), index=index)
            case TokenLogprobs(entries):
                return self._chunk({}, index=index, logprobs=chat_logprobs(entries))
            case _:
                return b""

    def keepalive(self) -> bytes:
        return KEEPALIVE_COMMENT

    def end(self) -> bytes:
        return _DONE


class CompletionStreamEncoder:
    """Completions chunks for one answer; reasoning and tool calls do not exist here.

    Args:
        meta: What every chunk repeats.
        include_usage: Whether a chunk with the usage and no choice follows the last one.
        choices: Choices of the answer, over all its prompts.
        echo: The prompt each choice starts with, in choice order; empty without ``echo``.
        prompt_only: Leave out what was generated (``max_tokens`` 0).
    """

    def __init__(
        self,
        meta: _Meta,
        *,
        include_usage: bool,
        choices: int = 1,
        echo: Sequence[str] = (),
        prompt_only: bool = False,
    ) -> None:
        self._meta = meta
        self._include_usage = include_usage
        self._choices = choices
        self._echo = tuple(echo)
        self._prompt_only = prompt_only
        self._usage: UsageEvent | None = None
        # Characters of each choice's text before its next logprobs. The text of a token is sent
        # before its logprobs, so what was sent so far is not where the token starts.
        self._offsets: dict[int, int] = {}

    def _chunk(
        self,
        text: str,
        finish: str | None = None,
        index: int = 0,
        logprobs: dict[str, object] | None = None,
    ) -> bytes:
        return sse_json(
            {
                "id": self._meta.id,
                "object": "text_completion",
                "created": self._meta.created,
                "model": self._meta.model,
                "choices": [
                    {"index": index, "text": text, "logprobs": logprobs, "finish_reason": finish}
                ],
            }
        )

    def _usage_chunk(self) -> bytes:
        return sse_json(
            {
                "id": self._meta.id,
                "object": "text_completion",
                "created": self._meta.created,
                "model": self._meta.model,
                "choices": [],
                "usage": openai_usage(self._usage),
            }
        )

    def _choice(self, event: OutputEvent, index: int) -> bytes:
        match event:
            case FinishEvent():
                finish = "length" if self._prompt_only else chat_finish_reason(event)
                return self._chunk("", finish, index=index)
            case _ if self._prompt_only:
                return b""
            case TextDelta(text) | ReasoningDelta(text):
                return self._chunk(text, index=index)
            case TokenLogprobs(entries):
                offset = self._offsets.get(index, 0)
                self._offsets[index] = offset + sum(len(entry.decoded or "") for entry in entries)
                return self._chunk("", index=index, logprobs=completion_logprobs(entries, offset))
            case _:
                return b""

    def start(self) -> bytes:
        return b"".join(self._chunk(text, index=index) for index, text in enumerate(self._echo))

    def encode(self, event: OutputEvent) -> bytes:
        match event:
            case ChoiceEvent(index, inner):
                return self._choice(inner, index)
            case UsageEvent():
                self._usage = _no_output(event) if self._prompt_only else event
                return b""
            case FinishEvent():
                # With several choices, each already sent its own finish chunk.
                frames = self._choice(event, 0) if self._choices == 1 else b""
                return frames + (self._usage_chunk() if self._include_usage else b"")
            case ErrorEvent():
                return _error_chunk(event, self._meta.id)
            case _:
                return self._choice(event, 0)

    def keepalive(self) -> bytes:
        return KEEPALIVE_COMMENT

    def end(self) -> bytes:
        return _DONE


def _error_chunk(event: ErrorEvent, request_id: str) -> bytes:
    return sse_json(openai_error(failure_for_event(event, request_id)))


# -- whole answers ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EchoedPrompt:
    """The prompt a Completions choice starts with (``echo``).

    Attributes:
        text: The prompt: as sent, or decoded when the client sent token ids.
        first: The text of its first token, which has no logprob.
        logprobs: Its other tokens, when the request asked for logprobs; ``None`` otherwise.
    """

    text: str
    first: str = ""
    logprobs: tuple[TokenLogprob, ...] | None = None


def _no_output(usage: UsageEvent) -> UsageEvent:
    """``usage`` of an answer whose generated tokens the client did not ask for."""
    return replace(usage, completion_tokens=0, reasoning_tokens=0)


def _with_prompt_logprobs(body: dict[str, object], answer: Collected) -> dict[str, object]:
    if answer.prompt_logprobs is not None:
        body["prompt_logprobs"] = prompt_logprobs_body(answer.prompt_logprobs)
    return body


def chat_completion_body(meta: _Meta, answers: list[Collected]) -> dict[str, object]:
    """The ``chat.completion`` object of a whole answer, one choice per answer."""
    body: dict[str, object] = {
        "id": meta.id,
        "object": "chat.completion",
        "created": meta.created,
        "model": meta.model,
        "system_fingerprint": None,
        "choices": [
            {
                "index": index,
                "message": chat_message(answer),
                "logprobs": chat_logprobs(answer.logprobs) if answer.logprobs else None,
                "finish_reason": _finish(answer),
            }
            for index, answer in enumerate(answers)
        ],
        "usage": openai_usage(answers[0].usage),
    }
    return _with_prompt_logprobs(body, answers[0])


def completion_body(
    meta: _Meta, answers: list[Collected], echo: Sequence[EchoedPrompt] = ()
) -> dict[str, object]:
    """The ``text_completion`` object of a whole answer, one choice per answer.

    Args:
        meta: The answer's id, time and model.
        answers: One per choice, prompt by prompt.
        echo: The prompt each choice starts with, in choice order; empty without ``echo``.
    """

    def choice(index: int, answer: Collected) -> dict[str, object]:
        text = answer.reasoning + answer.text
        logprobs = completion_logprobs(answer.logprobs) if answer.logprobs else None
        if echo:
            prompt = echo[index]
            text = prompt.text + text
            if prompt.logprobs is not None:
                # A token the tokenizer added in front (BOS) is not in the text that was sent.
                offset = len(prompt.first) if prompt.text.startswith(prompt.first) else 0
                logprobs = completion_logprobs(
                    [*prompt.logprobs, *answer.logprobs], offset, first=prompt.first
                )
        return {
            "index": index,
            "text": text,
            "logprobs": logprobs,
            "finish_reason": _finish(answer),
        }

    body: dict[str, object] = {
        "id": meta.id,
        "object": "text_completion",
        "created": meta.created,
        "model": meta.model,
        "choices": [choice(index, answer) for index, answer in enumerate(answers)],
        "usage": openai_usage(answers[0].usage),
    }
    return body if echo else _with_prompt_logprobs(body, answers[0])


# -- handlers ---------------------------------------------------------------------------------


async def create_chat_completion(request: web.Request) -> web.StreamResponse:
    """``POST /v1/chat/completions``."""
    serving = request.app[SERVING]
    chat = parse_chat_request(await read_body(request))
    serving.check_model(chat.model)
    conversation = serving.normalized(
        chat.conversation, request.headers, request_id=request[REQUEST_ID]
    )
    rendered = await serving.render_chat(
        RenderRequest(
            conversation=conversation,
            thinking=chat.thinking,
            chat_template_kwargs=chat.chat_template_kwargs,
            continue_final_message=chat.continue_final_message,
            named_tool_choice=chat.named_tool_choice,
        ),
        max_tokens=chat.max_tokens,
        protocol="openai",
    )
    if rendered.conversation is not None:
        conversation = rendered.conversation
    prompt = rendered.token_ids
    sampling = chat.sampling.build(serving.output_tokens(len(prompt), chat.max_tokens))
    public_id = request[REQUEST_ID]
    structured = serving.constraint(
        chat.output,
        conversation,
        tools=chat.tools,
        parallel_tool_calls=chat.parallel_tool_calls,
        rendered=rendered,
    )
    generation = await serving.start(
        prompt,
        sampling,
        public_id=public_id,
        tools=chat.tools,
        tools_in_prompt=bool(conversation.tools),
        parallel_tool_calls=chat.parallel_tool_calls,
        structured=structured,
        reasoning_budget=serving.reasoning_budget(chat.thinking, rendered=rendered),
        images=conversation.images,
        image_spans=rendered.image_spans,
        rendered=rendered,
        tool_schemas=ToolSchemas.from_tools(conversation.tools) if conversation.tools else None,
        prediction=chat.prediction,
        priority=chat.priority,
        latency=chat.latency,
    )
    meta = _Meta(f"chatcmpl-{public_id}", int(time.time()), serving.model_name)
    try:
        if chat.stream:
            encoder = ChatStreamEncoder(meta, include_usage=chat.include_usage, choices=sampling.n)
            return await serving.stream(request, generation, encoder)
        answers = await _answers(serving, generation, sampling.n)
        return web.json_response(chat_completion_body(meta, answers))
    finally:
        serving.finish(generation)


async def create_completion(request: web.Request) -> web.StreamResponse:
    """``POST /v1/completions``."""
    serving = request.app[SERVING]
    completion = parse_completion_request(await read_body(request))
    serving.check_model(completion.model)
    # The engine generates at least one token: with ``max_tokens`` 0 it is left out of the answer.
    limit = max(completion.max_tokens, 1)
    prompts = [
        await serving.tokenize_text(prompt, max_tokens=limit) for prompt in completion.prompts
    ]
    samplings = [
        completion.sampling.build(serving.output_tokens(len(prompt), limit)) for prompt in prompts
    ]
    wanted = samplings[0].n
    samplings = [_with_candidates(sampling, completion.best_of) for sampling in samplings]
    echo = await _echoed(serving, completion, prompts) if completion.echo else []
    public_id = request[REQUEST_ID]
    if len(prompts) == 1:
        generation = await serving.start(
            prompts[0],
            samplings[0],
            public_id=public_id,
            tools=False,
            priority=completion.priority,
            latency=completion.latency,
            raw_tokens=True,
        )
    else:
        generation = await serving.start_prompts(
            prompts,
            samplings,
            public_id=public_id,
            priority=completion.priority,
            latency=completion.latency,
        )
    meta = _Meta(f"cmpl-{public_id}", int(time.time()), serving.model_name)
    drawn = samplings[0].n
    try:
        if completion.stream:
            encoder = CompletionStreamEncoder(
                meta,
                include_usage=completion.include_usage,
                choices=len(prompts) * drawn,
                echo=[prompt.text for prompt in echo for _ in range(drawn)],
                prompt_only=completion.max_tokens == 0,
            )
            return await serving.stream(request, generation, encoder)
        answers = await _answers(serving, generation, len(prompts) * drawn)
        if completion.echo and completion.logprobs is not None:
            reported = (
                generation.batch.prompt_logprobs
                if generation.batch is not None
                else [answers[0].prompt_logprobs]
            )
            # A prompt of one token has no logprob to report.
            echo = [
                replace(prompt, logprobs=entries or ())
                for prompt, entries in zip(echo, reported, strict=True)
            ]
        kept: list[Collected] = []
        for start in range(0, len(answers), drawn):
            kept += _best(answers[start : start + drawn], wanted)
        for answer in kept:
            _trim(answer, completion)
        shown = [prompt for prompt in echo for _ in range(wanted)]
        return web.json_response(completion_body(meta, kept, shown))
    finally:
        serving.finish(generation)


def _with_candidates(sampling: SamplingParams, best_of: int) -> SamplingParams:
    """``sampling`` drawing ``best_of`` candidates, with the logprobs that rank them.

    Greedy candidates are all the same, so one is enough.
    """
    if best_of <= sampling.n or sampling.is_greedy:
        return sampling
    logprobs = 0 if sampling.logprobs is None else sampling.logprobs
    return replace(sampling, n=best_of, logprobs=logprobs)


def _best(candidates: list[Collected], count: int) -> list[Collected]:
    """The ``count`` candidates with the highest mean logprob per token, best first."""
    if len(candidates) == count:
        return candidates

    def score(answer: Collected) -> float:
        entries = answer.logprobs
        return sum(entry.logprob for entry in entries) / len(entries) if entries else -math.inf

    return sorted(candidates, key=score, reverse=True)[:count]


def _trim(answer: Collected, completion: CompletionRequest) -> None:
    """Take out of ``answer`` what the request did not ask for."""
    if completion.logprobs is None:
        answer.logprobs = []  # drawn only to rank the candidates
    if completion.max_tokens == 0:
        answer.text = answer.reasoning = ""
        answer.logprobs = []
        answer.finish = FinishEvent(FinishReason.LENGTH)
        if answer.usage is not None:
            answer.usage = _no_output(answer.usage)


async def _echoed(
    serving: Serving, completion: CompletionRequest, prompts: Sequence[tuple[int, ...]]
) -> list[EchoedPrompt]:
    """The prompts as the answer repeats them."""
    echoed: list[EchoedPrompt] = []
    for sent, token_ids in zip(completion.prompts, prompts, strict=True):
        text = sent if isinstance(sent, str) else (await serving.detokenize(token_ids))[0]
        first = ""
        if completion.logprobs is not None:
            first, _ = await serving.detokenize(token_ids[:1])
        echoed.append(EchoedPrompt(text, first))
    return echoed


async def _answers(serving: Serving, generation: Generation, count: int) -> list[Collected]:
    """The whole answer of every choice; raises if the request failed."""
    if count == 1:
        return [await serving.collect(generation)]
    return await serving.collect_choices(generation, count)


def _finish(answer: Collected) -> str:
    finish = answer.finish
    assert finish is not None  # noqa: S101  # collecting raises on an error
    return chat_finish_reason(finish)
