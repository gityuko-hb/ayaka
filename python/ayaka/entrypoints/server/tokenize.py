"""``POST /tokenize`` and ``POST /detokenize``: the model's tokenizer, without running the model.

The shapes are those of vLLM's endpoints of the same names, so a client written for one works with
the other:

* ``/tokenize`` takes ``prompt`` (a string, with ``add_special_tokens``, default true) or
  ``messages`` (a Chat Completions conversation, rendered with the model's chat template like a chat
  request, with ``tools``, ``chat_template_kwargs`` and ``continue_final_message``). It answers
  ``{"count", "max_model_len", "tokens"}``, and ``"token_strs"`` with ``return_token_strs``.
* ``/detokenize`` takes ``tokens`` (an array of ids) and answers ``{"prompt"}``.

A chat conversation is normalized for its client and rendered as a chat request would be, so the
count is the one a generation request with the same messages would see. Errors are in OpenAI's
shape.

This module imports aiohttp, from the ``serve`` extra; ``import ayaka`` does not load it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from aiohttp import web

from ayaka.core.errors import InvalidRequestError
from ayaka.entrypoints.render.selection import RenderRequest
from ayaka.entrypoints.server.http import read_body
from ayaka.entrypoints.server.openai.protocol import parse_chat_request
from ayaka.entrypoints.server.serving import REQUEST_ID, SERVING
from ayaka.entrypoints.wire.policy import apply_policy
from ayaka.entrypoints.wire.reader import JsonObject

if TYPE_CHECKING:
    from ayaka.entrypoints.server.serving import Serving

__all__ = ["create_detokenize", "create_tokenize"]

#: The fields of a chat ``/tokenize`` request that shape the prompt, passed to the chat reader.
_CHAT_FIELDS = (
    "messages",
    "tools",
    "tool_choice",
    "chat_template_kwargs",
    "continue_final_message",
)


async def create_tokenize(request: web.Request) -> web.Response:
    """``POST /tokenize``."""
    serving = request.app[SERVING]
    body = await read_body(request)
    apply_policy(body, "/tokenize")
    serving.check_model(body.string("model"))
    return_token_strs = body.flag("return_token_strs")
    if body.has("prompt") == body.has("messages"):
        raise InvalidRequestError("give prompt or messages, not both and not neither")
    if body.has("prompt"):
        prompt = body.string("prompt")
        if prompt is None:
            raise InvalidRequestError("prompt: must be a string", context={"param": "prompt"})
        tokens = await serving.count_text(
            prompt, add_special_tokens=body.flag("add_special_tokens", default=True)
        )
    else:
        tokens = await _chat_tokens(serving, body, request)
    answer: dict[str, object] = {
        "count": len(tokens),
        "max_model_len": serving.max_model_len,
        "tokens": list(tokens),
    }
    if return_token_strs:
        _, strings = await serving.detokenize(tokens, token_strings=True, decode_text=False)
        answer["token_strs"] = list(strings)
    return web.json_response(answer)


async def _chat_tokens(serving: Serving, body: JsonObject, request: web.Request) -> tuple[int, ...]:
    chat = parse_chat_request(
        JsonObject({key: body.raw(key) for key in _CHAT_FIELDS if body.has(key)})
    )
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
        vouch=False,
    )
    return rendered.token_ids


async def create_detokenize(request: web.Request) -> web.Response:
    """``POST /detokenize``."""
    serving = request.app[SERVING]
    body = await read_body(request)
    apply_policy(body, "/detokenize")
    serving.check_model(body.string("model"))
    raw = body.array("tokens", required=True)
    assert raw is not None  # noqa: S101  # required
    max_items = max(serving.max_model_len * 4, 65536)
    if len(raw) > max_items:
        raise InvalidRequestError(
            f"tokens: at most {max_items} token ids per request, got {len(raw)}",
            context={"param": "tokens"},
        )
    if not all(isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in raw):
        raise InvalidRequestError(
            "tokens: must be an array of non-negative token ids", context={"param": "tokens"}
        )
    text, _ = await serving.detokenize(tuple(cast("list[int]", raw)))
    return web.json_response({"prompt": text})
