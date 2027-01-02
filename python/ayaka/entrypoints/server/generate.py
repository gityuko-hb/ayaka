"""``POST /generate``: Ayaka's native token-in, token-out API.

A client that tokenizes and detokenizes on its own side (a trainer, an RL rollout worker, an
evaluation harness) wants the ids the model produced, not text the server parsed. This endpoint
takes ``prompt_token_ids`` (an array of ids) or ``prompt`` (text, tokenized as a Completions prompt)
and answers with the text *and* the token ids of every sequence. Nothing is parsed out of the text:
no reasoning block, no tool calls.

The request takes the sampling fields every generation endpoint reads (``n``, ``temperature``,
``top_p``, ``stop`` and the extensions), ``max_tokens`` (default: what the context leaves),
``logprobs`` (alternatives per token), ``prompt_logprobs``, ``priority``, ``ttft_slo_ms``,
``tbt_slo_ms``, ``timeout_s`` and ``stream``.

A whole answer::

    {"id", "model", "prompt_token_ids": [...],
     "outputs": [{"index", "text", "token_ids", "finish_reason", "stop_reason", "logprobs"}],
     "usage": {...}, "prompt_logprobs": [...]}      (the last only when asked for)

A stream sends one ``data:`` frame per step with ``outputs`` holding only what is new, a frame
with ``prompt_logprobs`` (when asked for) before the first token, a last frame with the finish
reasons and the usage, then ``data: [DONE]``. A logprob entry is
``{"token_id", "logprob", "rank", "top_logprobs": [{"token_id", "logprob"}]}``.

This module imports aiohttp, from the ``serve`` extra; ``import ayaka`` does not load it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from aiohttp import web

from ayaka.core.errors import InvalidRequestError
from ayaka.core.types import FinishReason
from ayaka.entrypoints.conversation import (
    ChoiceEvent,
    ErrorEvent,
    FinishEvent,
    PromptLogprobs,
    TextDelta,
    TokenDelta,
    TokenLogprobs,
    UsageEvent,
)
from ayaka.entrypoints.server.http import read_body
from ayaka.entrypoints.server.openai.protocol import openai_usage
from ayaka.entrypoints.server.serving import REQUEST_ID, SERVING
from ayaka.entrypoints.server.stream import KEEPALIVE_COMMENT, sse_json
from ayaka.entrypoints.wire.policy import apply_policy
from ayaka.entrypoints.wire.sampling import read_latency, read_priority, read_sampling

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.core.outputs import TokenLogprob
    from ayaka.entrypoints.conversation import Collected, OutputEvent
    from ayaka.entrypoints.wire.reader import JsonObject

__all__ = ["GenerateStreamEncoder", "create_generate", "generate_body", "token_logprobs_body"]


def token_logprobs_body(entries: Sequence[TokenLogprob]) -> list[dict[str, object]]:
    """Logprob entries by token id: the chosen token, its rank and its alternatives."""
    return [
        {
            "token_id": entry.token_id,
            "logprob": entry.logprob,
            "rank": entry.rank,
            "top_logprobs": [
                {"token_id": token, "logprob": logprob} for token, logprob in entry.top
            ],
        }
        for entry in entries
    ]


def _finish_reason(finish: FinishEvent | None) -> str | None:
    if finish is None:
        return None
    return "length" if finish.reason is FinishReason.LENGTH else "stop"


def generate_body(
    request_id: str, model: str, prompt: Sequence[int], answers: Sequence[Collected]
) -> dict[str, object]:
    """The answer of a request that does not stream, one output per sequence."""
    body: dict[str, object] = {
        "id": request_id,
        "model": model,
        "prompt_token_ids": list(prompt),
        "outputs": [
            {
                "index": index,
                "text": answer.text,
                "token_ids": answer.token_ids,
                "finish_reason": _finish_reason(answer.finish),
                "stop_reason": answer.finish.stop_sequence if answer.finish else None,
                "logprobs": token_logprobs_body(answer.logprobs) if answer.logprobs else None,
            }
            for index, answer in enumerate(answers)
        ],
        "usage": openai_usage(answers[0].usage),
    }
    if answers[0].prompt_logprobs is not None:
        body["prompt_logprobs"] = token_logprobs_body(answers[0].prompt_logprobs)
    return body


class GenerateStreamEncoder:
    """The SSE frames of a ``/generate`` stream: one frame per event batch item, then ``[DONE]``."""

    def __init__(self, request_id: str) -> None:
        self._id = request_id
        self._usage: UsageEvent | None = None
        self._finishes: dict[int, FinishEvent] = {}

    def start(self) -> bytes:
        return b""

    def _output(self, index: int, **fields: object) -> bytes:
        output: dict[str, object] = {"index": index, "text": "", "token_ids": []}
        output.update(fields)
        return sse_json({"id": self._id, "outputs": [output]})

    def _event(self, event: OutputEvent, index: int) -> bytes:
        match event:
            case TextDelta(text):
                return self._output(index, text=text)
            case TokenDelta(token_ids):
                return self._output(index, token_ids=list(token_ids))
            case TokenLogprobs(entries):
                return self._output(index, logprobs=token_logprobs_body(entries))
            case FinishEvent():
                self._finishes[index] = event
                return b""
            case _:
                return b""

    def encode(self, event: OutputEvent) -> bytes:
        match event:
            case ChoiceEvent(index, inner):
                return self._event(inner, index)
            case PromptLogprobs(entries):
                return sse_json({"id": self._id, "prompt_logprobs": token_logprobs_body(entries)})
            case UsageEvent():
                self._usage = event
                return b""
            case FinishEvent():
                self._finishes.setdefault(0, event)
                return self._last()
            case ErrorEvent(code, message):
                failure = {"code": code, "message": message, "retryable": event.retryable}
                return sse_json({"id": self._id, "error": failure})
            case _:
                return self._event(event, 0)

    def _last(self) -> bytes:
        outputs: list[dict[str, object]] = [
            {
                "index": index,
                "text": "",
                "token_ids": [],
                "finish_reason": _finish_reason(finish),
                "stop_reason": finish.stop_sequence,
            }
            for index, finish in sorted(self._finishes.items())
        ]
        return sse_json({"id": self._id, "outputs": outputs, "usage": openai_usage(self._usage)})

    def keepalive(self) -> bytes:
        return KEEPALIVE_COMMENT

    def end(self) -> bytes:
        return b"data: [DONE]\n\n"


def _prompt(body: JsonObject, *, max_model_len: int) -> str | tuple[int, ...]:
    if body.has("prompt") == body.has("prompt_token_ids"):
        raise InvalidRequestError(
            "give prompt or prompt_token_ids, not both and not neither",
            context={"param": "prompt_token_ids"},
        )
    if body.has("prompt"):
        return body.text("prompt")
    value = body.raw("prompt_token_ids")
    if isinstance(value, list):
        items = cast("list[object]", value)
        if len(items) > max_model_len:
            raise InvalidRequestError(
                f"prompt_token_ids: length {len(items)} exceeds max_model_len {max_model_len}",
                context={"param": "prompt_token_ids"},
            )
        if items and all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in items):
            return tuple(cast("list[int]", items))
    raise InvalidRequestError(
        "prompt_token_ids: must be a non-empty array of token ids",
        context={"param": "prompt_token_ids"},
    )


async def create_generate(request: web.Request) -> web.StreamResponse:
    """``POST /generate``."""
    serving = request.app[SERVING]
    body = await read_body(request)
    apply_policy(body, "/generate")
    serving.check_model(body.string("model"))
    stream = body.flag("stream")
    priority = read_priority(body)
    latency = read_latency(body)
    max_tokens = body.integer("max_tokens")
    fields = read_sampling(
        body,
        "/generate",
        logprobs=body.integer("logprobs"),
        prompt_logprobs=body.integer("prompt_logprobs"),
    )
    raw_prompt = _prompt(body, max_model_len=serving.max_model_len)
    prompt = await serving.tokenize_text(raw_prompt, max_tokens=max_tokens)
    sampling = fields.build(serving.output_tokens(len(prompt), max_tokens))
    public_id = request[REQUEST_ID]
    generation = await serving.start(
        prompt,
        sampling,
        public_id=public_id,
        tools=False,
        priority=priority,
        latency=latency,
        raw_tokens=True,
    )
    request_id = f"gen-{public_id}"
    try:
        if stream:
            return await serving.stream(request, generation, GenerateStreamEncoder(request_id))
        if sampling.n == 1:
            answers = [await serving.collect(generation)]
        else:
            answers = await serving.collect_choices(generation, sampling.n)
        return web.json_response(generate_body(request_id, serving.model_name, prompt, answers))
    finally:
        serving.finish(generation)
