"""The HTTP server: routes, request ids, keys, CORS, readiness and request bodies.

:func:`create_app` builds an aiohttp application around a
:class:`~ayaka.entrypoints.server.serving.Serving`, the state every handler shares. The server can
listen before the engine is ready: until :meth:`~ayaka.entrypoints.server.serving.Serving.attach`
is called every generation route answers 503 and ``/health`` says ``starting``.

Routes::

    GET  /health                ready (200), or starting / draining / stalled / dead (503); no key
                                needed
    GET  /metrics               Prometheus text; no per-request labels
    GET  /v1/models             the loaded model and its aliases
    POST /v1/chat/completions   OpenAI Chat Completions
    POST /v1/completions        OpenAI Completions
    POST /v1/responses          OpenAI Responses
    POST /v1/messages           Anthropic Messages
    POST /v1/messages/count_tokens   the prompt length of a Messages request
    POST /tokenize              a prompt or a chat conversation to token ids (vLLM's shape)
    POST /detokenize            token ids to text (vLLM's shape)
    POST /generate              Ayaka's native API: token ids (or text) in, text and token ids out

The middleware maps every exception through
:func:`~ayaka.entrypoints.server.failures.failure_for` and renders it in the shape of the route's
protocol; an error on an Anthropic route also carries its request id in a ``request-id`` header,
as Anthropic's API does.

This module imports aiohttp, from the ``serve`` extra; ``import ayaka`` does not load it.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import time
import uuid
from typing import TYPE_CHECKING, Final, cast

from aiohttp import web
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ayaka.core.errors import EngineError, InvalidRequestError
from ayaka.engine.seam import EngineState
from ayaka.entrypoints.server.failures import AnswerFailedError, ErrorRenderer, failure_for
from ayaka.entrypoints.server.serving import REQUEST_ID, SERVING, Readiness
from ayaka.entrypoints.wire.reader import JsonObject
from ayaka.utils.parsing import parse_json_strict

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from ayaka.configs.server import ServerConfig
    from ayaka.entrypoints.server.serving import Serving

__all__ = ["create_app", "read_body"]

_LOG = logging.getLogger("ayaka.serve")


# -- reading request bodies -------------------------------------------------------------------


async def read_body(request: web.Request) -> JsonObject:
    """The request body as a JSON object.

    Raises:
        InvalidRequestError: If it is not one JSON object (repeated keys included).
        HTTPRequestEntityTooLarge: If it is larger than the server accepts.
    """
    raw = await request.read()
    try:
        value = parse_json_strict(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise InvalidRequestError(f"the body is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise InvalidRequestError("the body must be a JSON object")
    return JsonObject(cast("dict[str, object]", value))


# -- the application --------------------------------------------------------------------------


_ROUTE_LABELS: Final = (
    "/health",
    "/metrics",
    "/v1/models",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/responses",
    "/v1/responses/{id}",
    "/tokenize",
    "/detokenize",
    "/generate",
    "/mcp",
)

type Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]


def _is_anthropic(path: str) -> bool:
    return path.startswith("/v1/messages")


def _renderer(path: str) -> ErrorRenderer:
    """Errors on the Anthropic routes in Anthropic's shape, everywhere else in OpenAI's."""
    if _is_anthropic(path):
        from ayaka.entrypoints.server.anthropic.protocol import anthropic_error

        return anthropic_error
    from ayaka.entrypoints.server.openai.protocol import openai_error

    return openai_error


def _route_label(request: web.Request) -> str:
    if request.path in _ROUTE_LABELS:
        return request.path
    if request.path.startswith("/v1/responses/"):
        return "/v1/responses/{id}"
    return "other"


@web.middleware
async def _middleware(request: web.Request, handler: Handler) -> web.StreamResponse:
    serving = request.app[SERVING]
    request_id = uuid.uuid4().hex
    request[REQUEST_ID] = request_id
    started = time.monotonic()
    response: web.StreamResponse
    cors = _cors_origin(serving.config, request)
    try:
        if request.method == "OPTIONS" and cors is not None:
            response = web.Response(status=204, headers=_preflight_headers(request))
        else:
            _authorize(serving.config, request)
            response = await handler(request)
    except asyncio.CancelledError:
        _LOG.info("request %s %s: client went away", request_id, request.path)
        raise
    except Exception as exc:
        failure = failure_for(exc, request_id)
        if failure.status >= 500 and not isinstance(exc, (EngineError, AnswerFailedError)):
            _LOG.exception("request %s %s failed", request_id, request.path)
        else:
            _LOG.info(
                "request %s %s: %d %s", request_id, request.path, failure.status, failure.code
            )
        headers = failure.headers
        if _is_anthropic(request.path):
            headers["request-id"] = request_id  # read by the Anthropic SDK as the request id
        response = web.json_response(
            _renderer(request.path)(failure), status=failure.status, headers=headers
        )
    if not response.prepared:
        response.headers["x-request-id"] = request_id
        if cors is not None:
            response.headers["Access-Control-Allow-Origin"] = cors
            response.headers["Vary"] = "Origin"
    serving.metrics.http.labels(_route_label(request), str(response.status)).inc()
    _LOG.debug(
        "request %s %s %d in %.3f s",
        request_id,
        request.path,
        response.status,
        time.monotonic() - started,
    )
    return response


def _authorize(config: ServerConfig, request: web.Request) -> None:
    if request.path in ("/health", "/mcp"):
        return
    if request.path.startswith("/admin/"):
        admin_key = config.admin_api_key
        if admin_key is None:
            raise web.HTTPForbidden(text="admin endpoints require --admin-api-key")
        offered = request.headers.get("x-admin-api-key")
        if offered is None:
            scheme, _, value = request.headers.get("Authorization", "").partition(" ")
            offered = value.strip() if scheme.lower() == "bearer" else None
        if offered is None or not hmac.compare_digest(offered.encode(), admin_key.encode()):
            raise web.HTTPUnauthorized(text="a valid admin API key is required")
        return
    key = config.api_key
    if key is None:
        return
    offered = request.headers.get("x-api-key")
    if offered is None:
        scheme, _, value = request.headers.get("Authorization", "").partition(" ")
        offered = value.strip() if scheme.lower() == "bearer" else None
    if offered is None or not hmac.compare_digest(offered.encode(), key.encode()):
        raise web.HTTPUnauthorized(text="a valid API key is required")


def _cors_origin(config: ServerConfig, request: web.Request) -> str | None:
    allowed = config.cors_origins
    if not allowed:
        return None
    origins = request.headers.getall("Origin", [])
    if not origins:
        return None
    if request.path == "/mcp":
        if len(origins) != 1:
            return None
        from ayaka.entrypoints.mcp.policy import is_allowed_origin

        explicit = tuple(item for item in allowed if item != "*")
        return origins[0] if is_allowed_origin(origins[0], explicit) else None
    if "*" in allowed:
        return "*"
    if len(origins) != 1:
        return None
    return origins[0] if origins[0] in allowed else None


def _preflight_headers(request: web.Request) -> dict[str, str]:
    asked = request.headers.get("Access-Control-Request-Headers", "")
    return {
        "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
        "Access-Control-Allow-Headers": asked or "Authorization, Content-Type, x-api-key",
        "Access-Control-Max-Age": "600",
    }


async def _health(request: web.Request) -> web.Response:
    serving = request.app[SERVING]
    if serving.llm is not None and serving.llm.health().state is EngineState.DEAD:
        serving.status = Readiness.DEAD
    status = serving.status
    if status is Readiness.READY and serving.stalled():
        return web.json_response({"status": "stalled"}, status=503)
    return web.json_response(
        {"status": status.value}, status=200 if status is Readiness.READY else 503
    )


async def _metrics(request: web.Request) -> web.Response:
    serving = request.app[SERVING]
    body = generate_latest(serving.metrics.registry)
    return web.Response(body=body, headers={"Content-Type": CONTENT_TYPE_LATEST})


async def _models(request: web.Request) -> web.Response:
    serving = request.app[SERVING]
    if "anthropic-version" in request.headers:
        from ayaka.entrypoints.server.anthropic.messages import models_listing

        return web.json_response(models_listing(serving.model_names, serving.created))
    data: list[dict[str, object]] = []
    for name in serving.model_names:
        entry: dict[str, object] = {
            "id": name,
            "object": "model",
            "created": serving.created,
            "owned_by": "ayaka",
            "max_model_len": serving.max_model_len or None,
            # The longest context one request gets on this machine (the KV cache's limit).
            "max_context_tokens": serving.max_context_tokens or None,
            # Whether identical prompt prefixes are read from the cache (``ayaka connect`` step 6).
            "prefix_cache": serving.prefix_cache,
        }
        if serving.suggested_tool_call_parser is not None:
            entry["suggested_tool_call_parser"] = serving.suggested_tool_call_parser
        data.append(entry)
    return web.json_response({"object": "list", "data": data})


def create_app(serving: Serving, *, stop_event: asyncio.Event | None = None) -> web.Application:
    """The aiohttp application for ``serving``.

    Args:
        serving: The shared state; attach an engine to it to start answering.
        stop_event: Optional graceful shutdown event wired into the opt-in MCP ``stop`` tool.
    """
    from ayaka.entrypoints.server.anthropic import messages as anthropic_messages
    from ayaka.entrypoints.server.generate import create_generate
    from ayaka.entrypoints.server.openai import chat as openai_chat
    from ayaka.entrypoints.server.openai import responses as openai_responses
    from ayaka.entrypoints.server.tokenize import create_detokenize, create_tokenize

    app = web.Application(middlewares=[_middleware], client_max_size=serving.config.max_body_bytes)
    app[SERVING] = serving
    app.router.add_get("/health", _health)
    app.router.add_get("/metrics", _metrics)
    app.router.add_get("/v1/models", _models)
    app.router.add_post("/v1/chat/completions", openai_chat.create_chat_completion)
    app.router.add_post("/v1/completions", openai_chat.create_completion)
    app.router.add_post("/v1/responses", openai_responses.create_response)
    app.router.add_get("/v1/responses/{response_id}", openai_responses.get_response)
    app.router.add_delete("/v1/responses/{response_id}", openai_responses.delete_response)
    app.router.add_post("/v1/messages", anthropic_messages.create_message)
    app.router.add_post("/v1/messages/count_tokens", anthropic_messages.count_tokens)
    app.router.add_post("/tokenize", create_tokenize)
    app.router.add_post("/detokenize", create_detokenize)
    app.router.add_post("/generate", create_generate)
    if serving.config.mcp_enabled:
        from ayaka.entrypoints.mcp.http import McpHttpBridge
        from ayaka.entrypoints.mcp.policy import McpAccessPolicy
        from ayaka.entrypoints.mcp.server import McpServer
        from ayaka.entrypoints.mcp.tools import McpServerContext, build_default_tools

        policy = McpAccessPolicy(
            transport="http",
            allow_write=serving.config.mcp_allow_write,
            api_key=serving.config.api_key,
            admin_api_key=serving.config.admin_api_key,
            allowed_origins=tuple(
                origin for origin in serving.config.cors_origins if origin != "*"
            ),
        )
        context = McpServerContext(
            serving=serving,
            stop_event=stop_event,
            api_key=serving.config.api_key,
            admin_api_key=serving.config.admin_api_key,
        )
        mcp_server = McpServer(build_default_tools(context), policy=policy)
        McpHttpBridge(mcp_server, max_body_bytes=serving.config.max_body_bytes).mount(app)
    return app
