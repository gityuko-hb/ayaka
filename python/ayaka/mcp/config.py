"""Configuration of the MCP client and of each server it connects to.

Frozen records, validated at construction with :class:`~ayaka.core.errors.ConfigError`.

Design choices for stable prompt caching and secret hygiene:

* A server's default ``id`` and ``tool_prefix`` are derived deterministically from its configured
  name/id (``"web"`` gives ``web_search``), never from a random UUID, so rendered tool lists keep
  a stable prompt prefix across restarts.
* ``bearer_token`` is excluded from ``repr`` so credentials never appear in logs or tracebacks.
* ``required`` servers abort start-up; optional servers may fail without taking the rest down.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit

from ayaka.core.errors import ConfigError
from ayaka.utils.validation import require_bool, require_int, require_nonempty_text, require_number

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "DEFAULT_MAX_MESSAGE_BYTES",
    "DEFAULT_TOOL_TIMEOUT_SECS",
    "McpClientConfig",
    "McpHttpSource",
    "McpProcessSource",
    "McpServerConfig",
    "McpServerSource",
    "McpWebSocketSource",
    "slugify",
]

#: Default timeout in seconds for a single tool call.
DEFAULT_TOOL_TIMEOUT_SECS: Final[float] = 30.0
#: Largest single JSON-RPC message a transport accepts: tool results can be large.
DEFAULT_MAX_MESSAGE_BYTES: Final[int] = 32 * 1024 * 1024

_NAME_UNSAFE: Final = re.compile(r"[^A-Za-z0-9_-]+")
_PREFIX_OK: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")


def slugify(text: str) -> str:
    """Lower-case ``text``; every run of characters outside ``[A-Za-z0-9_-]`` becomes ``_``."""
    return _NAME_UNSAFE.sub("_", text.strip().lower()).strip("_")


def _positive(value: object, name: str) -> float:
    number = require_number(value, name)
    if not math.isfinite(number) or number <= 0:
        raise ConfigError(name, "INVALID_RANGE", f"must be finite and > 0, got {number}")
    return number


def _check_headers(headers: Mapping[str, str], path: str) -> None:
    for key, value in headers.items():
        if not isinstance(key, str) or not isinstance(value, str) or not key:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ConfigError(path, "HEADER_INVALID", "header names and values must be strings")
        if "\n" in key or "\r" in key or "\n" in value or "\r" in value:
            raise ConfigError(path, "HEADER_INVALID", f"header {key!r} contains a line break")


def _check_url(url: str, schemes: tuple[str, ...], path: str) -> None:
    parts = urlsplit(url)
    if parts.scheme not in schemes or not parts.netloc:
        raise ConfigError(path, "URL_INVALID", f"must be an {'/'.join(schemes)} URL, got {url!r}")


@dataclass(frozen=True, slots=True, kw_only=True)
class McpHttpSource:
    """MCP over Streamable HTTP (JSON-RPC in POST bodies, answers as JSON or SSE).

    Attributes:
        url: The MCP endpoint (``http://`` or ``https://``).
        timeout_secs: Seconds one protocol request (not a tool call) may take.
        headers: Extra headers on every request (API keys, versions).
    """

    url: str
    timeout_secs: float | None = None
    headers: Mapping[str, str] = field(default_factory=dict[str, str])

    def __post_init__(self) -> None:
        _check_url(
            require_nonempty_text(self.url, "mcp.http.url"), ("http", "https"), "mcp.http.url"
        )
        if self.timeout_secs is not None:
            _positive(self.timeout_secs, "mcp.http.timeout_secs")
        _check_headers(self.headers, "mcp.http.headers")
        object.__setattr__(self, "headers", MappingProxyType(dict(self.headers)))


@dataclass(frozen=True, slots=True, kw_only=True)
class McpWebSocketSource:
    """MCP over one WebSocket (``ws://`` or ``wss://``), one JSON-RPC message per text frame.

    Attributes:
        url: The WebSocket URL.
        timeout_secs: Seconds the connection handshake and one protocol request may take.
        headers: Extra headers of the handshake.
    """

    url: str
    timeout_secs: float | None = None
    headers: Mapping[str, str] = field(default_factory=dict[str, str])

    def __post_init__(self) -> None:
        _check_url(require_nonempty_text(self.url, "mcp.ws.url"), ("ws", "wss"), "mcp.ws.url")
        if self.timeout_secs is not None:
            _positive(self.timeout_secs, "mcp.ws.timeout_secs")
        _check_headers(self.headers, "mcp.ws.headers")
        object.__setattr__(self, "headers", MappingProxyType(dict(self.headers)))


@dataclass(frozen=True, slots=True, kw_only=True)
class McpProcessSource:
    """A local MCP server run as a child process, speaking newline-delimited JSON on stdio.

    Attributes:
        command: Executable to run.
        args: Its arguments.
        work_dir: Working directory of the child.
        env: Variables added to (or, with ``inherit_env=False``, used instead of) the environment.
        inherit_env: Whether the child sees this process's environment. ``False`` hands it only
            ``env`` plus a short allow-list (``PATH``, ``HOME``, locale), so a tool server does not
            read the host's secrets unless asked.
    """

    command: str
    args: tuple[str, ...] = ()
    work_dir: str | None = None
    env: Mapping[str, str] | None = None
    inherit_env: bool = True

    def __post_init__(self) -> None:
        require_nonempty_text(self.command, "mcp.process.command")
        require_bool(self.inherit_env, "mcp.process.inherit_env")
        if any(not isinstance(arg, str) for arg in self.args):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ConfigError("mcp.process.args", "ARG_INVALID", "every argument must be a string")
        if self.env is not None:
            for k, v in self.env.items():
                if not isinstance(k, str) or not isinstance(v, str) or not k:  # pyright: ignore[reportUnnecessaryIsInstance]
                    raise ConfigError(
                        "mcp.process.env", "ENV_INVALID", "env keys and values must be strings"
                    )
            object.__setattr__(self, "env", MappingProxyType(dict(self.env)))


type McpServerSource = McpHttpSource | McpWebSocketSource | McpProcessSource


@dataclass(frozen=True, slots=True, kw_only=True)
class McpServerConfig:
    """One MCP server.

    Attributes:
        id: Unique, stable identifier; routes calls and names the connection. Defaults to a slug
            of ``name``.
        name: Display name, for logs.
        source: How to reach it.
        enabled: A disabled server is ignored at start-up.
        prefix_tools: Prefix every tool name with ``tool_prefix`` so two servers cannot collide.
        tool_prefix: The prefix; defaults to the slug of ``id``.
        resources: Resource URI patterns the server provides (informational).
        bearer_token: Sent as ``Authorization: Bearer`` on HTTP and WebSocket. Never printed.
        required: Start-up fails if this server cannot be reached.
        tool_timeout_secs: Per-server override of the client's tool timeout.
        max_concurrent_calls: Cap of simultaneous tool calls to this server.
    """

    id: str = ""
    name: str = ""
    source: McpServerSource
    enabled: bool = True
    prefix_tools: bool = True
    tool_prefix: str | None = None
    resources: tuple[str, ...] | None = None
    bearer_token: str | None = field(default=None, repr=False)
    required: bool = False
    tool_timeout_secs: float | None = None
    max_concurrent_calls: int | None = None

    def __post_init__(self) -> None:
        server_id = self.id or slugify(self.name)
        if not server_id:
            raise ConfigError("mcp.server.id", "ID_MISSING", "a server needs an id or a name")
        object.__setattr__(self, "id", server_id)
        require_bool(self.enabled, "mcp.server.enabled")
        require_bool(self.required, "mcp.server.required")
        require_bool(self.prefix_tools, "mcp.server.prefix_tools")
        if self.prefix_tools:
            prefix = self.tool_prefix if self.tool_prefix is not None else slugify(server_id)
            if not _PREFIX_OK.fullmatch(prefix):
                raise ConfigError(
                    "mcp.server.tool_prefix",
                    "PREFIX_INVALID",
                    f"{prefix!r} must match [A-Za-z0-9][A-Za-z0-9_-]{{0,31}}",
                )
            object.__setattr__(self, "tool_prefix", prefix)
        else:
            object.__setattr__(self, "tool_prefix", None)
        if self.bearer_token is not None and (
            "\r" in self.bearer_token or "\n" in self.bearer_token
        ):
            raise ConfigError(
                "mcp.server.bearer_token",
                "HEADER_INVALID",
                "bearer_token must not contain line breaks",
            )
        if self.tool_timeout_secs is not None:
            _positive(self.tool_timeout_secs, "mcp.server.tool_timeout_secs")
        if self.max_concurrent_calls is not None:
            require_int(self.max_concurrent_calls, "mcp.server.max_concurrent_calls", minimum=1)

    def auth_headers(self, headers: Mapping[str, str]) -> dict[str, str]:
        """``headers`` plus the bearer token (the token wins over a hand-written Authorization)."""
        merged = dict(headers)
        if self.bearer_token:
            merged = {k: v for k, v in merged.items() if k.lower() != "authorization"}
            merged["Authorization"] = f"Bearer {self.bearer_token}"
        return merged


@dataclass(frozen=True, slots=True, kw_only=True)
class McpClientConfig:
    """The client and its policies.

    Attributes:
        servers: The servers, in priority order (earlier wins a tool-name collision).
        auto_register_tools: Discover tools at start-up and keep them in the registry.
        tool_timeout_secs: Seconds one tool call may take (after it got its concurrency slot).
        max_concurrent_calls: Simultaneous tool calls across all servers.
        connect_timeout_secs: Seconds to connect and initialize one server.
        max_result_chars: Longest tool result handed to the model; ``None`` keeps it whole.
        max_message_bytes: Largest JSON-RPC message a transport accepts.
        refresh_on_list_changed: Re-read a server's tools when it says they changed.
        fail_fast: Any server failing at start-up aborts start-up (``required`` for all).
        reconnect_backoff_secs: First wait before reconnecting a dropped server; doubles per
            failure up to ``reconnect_backoff_max_secs``.
        reconnect_backoff_max_secs: Longest such wait.
    """

    servers: tuple[McpServerConfig, ...] = ()
    auto_register_tools: bool = True
    tool_timeout_secs: float = DEFAULT_TOOL_TIMEOUT_SECS
    max_concurrent_calls: int = 10
    connect_timeout_secs: float = 30.0
    max_result_chars: int | None = None
    max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES
    refresh_on_list_changed: bool = True
    fail_fast: bool = False
    reconnect_backoff_secs: float = 1.0
    reconnect_backoff_max_secs: float = 30.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "servers", tuple(self.servers))
        seen: set[str] = set()
        for server in self.servers:
            if server.id in seen:
                raise ConfigError("mcp.servers", "ID_DUPLICATE", f"server id {server.id!r} twice")
            seen.add(server.id)
        _positive(self.tool_timeout_secs, "mcp.tool_timeout_secs")
        _positive(self.connect_timeout_secs, "mcp.connect_timeout_secs")
        _positive(self.reconnect_backoff_secs, "mcp.reconnect_backoff_secs")
        _positive(self.reconnect_backoff_max_secs, "mcp.reconnect_backoff_max_secs")
        require_int(self.max_concurrent_calls, "mcp.max_concurrent_calls", minimum=1)
        require_int(self.max_message_bytes, "mcp.max_message_bytes", minimum=1024)
        if self.max_result_chars is not None:
            require_int(self.max_result_chars, "mcp.max_result_chars", minimum=1)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> McpClientConfig:
        """Build a config from parsed JSON/TOML mapping data.

        A source is ``{"type": "http"|"process"|"websocket", ...}`` (case-insensitive).
        ``tool_timeout_secs`` and ``max_concurrent_calls`` may be ``null`` for the defaults.
        """
        servers = tuple(_server_from_mapping(item) for item in data.get("servers", ()))
        extra = {
            key: data[key]
            for key in (
                "auto_register_tools",
                "tool_timeout_secs",
                "max_concurrent_calls",
                "connect_timeout_secs",
                "max_result_chars",
                "max_message_bytes",
                "refresh_on_list_changed",
                "fail_fast",
            )
            if data.get(key) is not None
        }
        return cls(servers=servers, **extra)


def _server_from_mapping(item: Mapping[str, Any]) -> McpServerConfig:
    raw = dict(item["source"]) if "source" in item else {}
    kind = str(raw.pop("type", "")).lower()
    source: McpServerSource
    match kind:
        case "http":
            source = McpHttpSource(**raw)
        case "websocket" | "ws":
            source = McpWebSocketSource(**raw)
        case "process":
            raw["args"] = tuple(raw.get("args") or ())
            source = McpProcessSource(**raw)
        case _:
            raise ConfigError("mcp.server.source.type", "TYPE_UNKNOWN", f"unknown source {kind!r}")
    fields_ = {k: v for k, v in item.items() if k != "source" and v is not None}
    if isinstance(fields_.get("resources"), list):
        fields_["resources"] = tuple(fields_["resources"])
    return McpServerConfig(source=source, **fields_)
