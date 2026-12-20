"""How the HTTP server listens, who may call it and how it streams.

``ServerConfig`` is a frozen value validated at construction. Its values come from the command
line, then from the ``[server]`` table of a configuration file, then from the defaults here, in
that order and from nowhere else: no environment variable changes the server.

The API key is kept out of :meth:`~ayaka.configs.base.ConfigMixin.to_dict` and the fingerprint, so
printing or hashing the configuration never reveals it.
"""

from __future__ import annotations

import difflib
import ipaddress
import math
import os
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast

from ayaka.configs.base import ConfigMixin
from ayaka.configs.session import (
    DEFAULT_SESSION_MAX_ENTRIES,
    DEFAULT_SESSION_TTL_SECONDS,
    SessionConfig,
)
from ayaka.core.errors import ConfigError

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "DEFAULT_PORT",
    "DEFAULT_REASONING_EFFORT_BUDGETS",
    "OverlongPolicy",
    "ServerConfig",
    "user_config_path",
]

type OverlongPolicy = Literal["reject", "truncate"]
_OVERLONG_POLICIES: Final = ("reject", "truncate")

#: The port ``ayaka serve`` listens on unless told otherwise.
DEFAULT_PORT: Final = 8000

#: Default maximum reasoning token budgets per normalized effort level.
DEFAULT_REASONING_EFFORT_BUDGETS: Final[tuple[tuple[str, int], ...]] = (
    ("minimal", 128),
    ("low", 512),
    ("medium", 2048),
    ("high", 8192),
    ("max", 16384),
)
_VALID_EFFORT_BUDGET_KEYS: Final = frozenset(("minimal", "low", "medium", "high", "max"))

_MIB: Final = 1024 * 1024


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True, slots=True)
class ServerConfig(ConfigMixin):
    """The settings of ``ayaka serve``.

    Attributes:
        host: Address to bind. The default answers this machine only.
        port: TCP port, ``0`` for any free port.
        api_key: When set, every request but ``/health`` must carry it, as
            ``Authorization: Bearer <key>`` or ``x-api-key: <key>``.
        cors_origins: Origins a browser may call from; ``*`` allows any. Empty sends no CORS
            headers, so browsers refuse cross-origin calls.
        max_body_bytes: Largest request body accepted; a larger one gets 413.
        shutdown_timeout: Seconds requests in flight get to finish after SIGINT or SIGTERM
            before they are cancelled at the next step boundary.
        sse_coalesce_ms: Milliseconds a stream waits after a token for more tokens to put in the
            same frame. ``0`` writes what is ready at once (a provisional default: no measurement
            yet shows that waiting pays).
        keepalive_seconds: Idle seconds after which a stream sends a keepalive frame, so proxies do
            not cut a connection while a long prompt is being read.
        slow_client_seconds: Seconds a client may leave what was written to it untaken (on Linux,
            counted from when its socket stops acknowledging bytes), or one write may block,
            before the request is cancelled and the connection cut. Checked about once a second.
            The engine never waits for a client.
        stall_seconds: Seconds the engine may have work without making progress before
            ``/health`` reports it ``stalled`` (503). Long by default: the first use of a new
            shape can compile an attention kernel inside one step.
        served_model_names: Names clients may use for the model, the first one reported in
            responses. Empty: the name the model was loaded by.
        reasoning_parser: Name of the model's reasoning format, or ``None``.
        tool_call_parser: Name of the model's tool-call format, or ``None``; without one,
            requests that offer tools are refused.
        normalize_prompts: Apply the recorded clients' churn rules to their prompts before
            tokenization, so the prefix cache hits across sessions and versions. Off returns
            every prompt unchanged.

    Raises:
        ConfigError: If a value is out of range.
    """

    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    api_key: str | None = field(default=None, repr=False)
    admin_api_key: str | None = field(default=None, repr=False)
    cors_origins: tuple[str, ...] = ()
    max_body_bytes: int = 32 * _MIB
    shutdown_timeout: float = 30.0
    sse_coalesce_ms: int = 0
    keepalive_seconds: float = 15.0
    slow_client_seconds: float = 30.0
    stall_seconds: float = 60.0
    served_model_names: tuple[str, ...] = ()
    reasoning_parser: str | None = None
    tool_call_parser: str | None = None
    tool_strict_level: Literal["auto", "function", "parameter"] = "auto"
    engine_grpc: str | None = None
    normalize_prompts: bool = True
    overlong_policy: OverlongPolicy = "reject"
    mcp_enabled: bool = False
    mcp_allow_write: bool = False
    session_dir: str | None = None
    session_max_entries: int = DEFAULT_SESSION_MAX_ENTRIES
    session_max_mb: int = 128
    session_ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS
    reasoning_effort_budgets: tuple[tuple[str, int], ...] = DEFAULT_REASONING_EFFORT_BUDGETS

    def __post_init__(self) -> None:
        if self.tool_strict_level not in ("auto", "function", "parameter"):  # pyright: ignore[reportUnnecessaryComparison]
            raise ConfigError(
                "server.tool_strict_level",
                "INVALID_CHOICE",
                f"must be auto, function or parameter, got {self.tool_strict_level!r}",
            )
        if self.engine_grpc is not None and (
            not isinstance(self.engine_grpc, str) or not self.engine_grpc  # pyright: ignore[reportUnnecessaryIsInstance]
        ):
            raise ConfigError("server.engine_grpc", "INVALID", "must be a non-empty gRPC target")
        if not isinstance(self.host, str) or not self.host:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ConfigError("server.host", "INVALID", "must be a non-empty host name or address")
        _int(self.port, "server.port", 0, 65535)
        if self.api_key is not None and (not isinstance(self.api_key, str) or not self.api_key):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ConfigError("server.api_key", "INVALID", "must be a non-empty string")
        if self.admin_api_key is not None and (
            not isinstance(self.admin_api_key, str) or not self.admin_api_key  # pyright: ignore[reportUnnecessaryIsInstance]
        ):
            raise ConfigError("server.admin_api_key", "INVALID", "must be a non-empty string")
        _strings(self.cors_origins, "server.cors_origins")
        _int(self.max_body_bytes, "server.max_body_bytes", 1024, None)
        _seconds(self.shutdown_timeout, "server.shutdown_timeout", allow_zero=True)
        _int(self.sse_coalesce_ms, "server.sse_coalesce_ms", 0, 1000)
        _seconds(self.keepalive_seconds, "server.keepalive_seconds", allow_zero=False)
        _seconds(self.slow_client_seconds, "server.slow_client_seconds", allow_zero=False)
        _seconds(self.stall_seconds, "server.stall_seconds", allow_zero=False)
        _strings(self.served_model_names, "server.served_model_names")
        if len(set(self.served_model_names)) != len(self.served_model_names):
            raise ConfigError("server.served_model_names", "DUPLICATE", "names must be unique")
        if cast("object", self.overlong_policy) not in _OVERLONG_POLICIES:
            raise ConfigError(
                "server.overlong_policy",
                "INVALID_CHOICE",
                f"must be one of {_OVERLONG_POLICIES}",
            )
        if not isinstance(self.mcp_enabled, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ConfigError("server.mcp_enabled", "INVALID_TYPE", "must be a boolean")
        if not isinstance(self.mcp_allow_write, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ConfigError("server.mcp_allow_write", "INVALID_TYPE", "must be a boolean")
        if self.mcp_allow_write and not self.mcp_enabled:
            raise ConfigError(
                "server.mcp_allow_write",
                "INVALID",
                "mcp_allow_write requires mcp_enabled=True (--mcp)",
            )
        if self.mcp_enabled and self.mcp_allow_write and self.admin_api_key is None:
            raise ConfigError(
                "server.admin_api_key",
                "REQUIRED",
                "--mcp-allow-write over HTTP requires --admin-api-key or --admin-api-key-file",
            )
        if (
            self.mcp_enabled
            and not self.is_loopback
            and self.api_key is None
            and self.admin_api_key is None
        ):
            raise ConfigError(
                "server.api_key",
                "REQUIRED",
                "non-loopback --mcp requires --api-key or --admin-api-key",
            )
        if self.session_dir is not None and (
            not isinstance(self.session_dir, str) or not self.session_dir.strip()  # pyright: ignore[reportUnnecessaryIsInstance]
        ):
            raise ConfigError("server.session_dir", "INVALID", "must be a non-empty directory path")
        _int(self.session_max_entries, "server.session_max_entries", 1, None)
        _int(self.session_max_mb, "server.session_max_mb", 1, None)
        _seconds(self.session_ttl_seconds, "server.session_ttl_seconds", allow_zero=False)
        _effort_budgets(self.reasoning_effort_budgets, "server.reasoning_effort_budgets")

    def reasoning_budget_for_effort(self, effort: str) -> int | None:
        """Configured reasoning token budget for ``effort``, or ``None`` if unmapped."""
        for level, budget in self.reasoning_effort_budgets:
            if level == effort:
                return budget
        return None

    @property
    def session(self) -> SessionConfig:
        """Session-store settings derived from the server configuration."""
        return SessionConfig(
            max_sessions=self.session_max_entries,
            max_bytes=self.session_max_mb * _MIB,
            ttl_seconds=self.session_ttl_seconds,
            persist_dir=Path(self.session_dir) if self.session_dir is not None else None,
        )

    @property
    def is_loopback(self) -> bool:
        """Whether only this machine can reach the server."""
        return _is_loopback(self.host)

    @classmethod
    def from_mapping(cls, values: Mapping[str, object], *, path: str = "server") -> ServerConfig:
        """Build from a ``[server]`` table of a configuration file.

        Lists become tuples. A key this class does not have is an error, so a typo cannot be
        silently ignored.

        Raises:
            ConfigError: For an unknown key or a bad value.
        """
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            hints = [
                f"{key} (did you mean {close[0]}?)" if close else key
                for key in unknown
                for close in [difflib.get_close_matches(key, known, n=1)]
            ]
            raise ConfigError(path, "UNKNOWN_KEY", f"unknown keys: {', '.join(hints)}")
        converted: dict[str, object] = {}
        for key, value in values.items():
            if key == "reasoning_effort_budgets" and isinstance(value, dict):
                converted[key] = tuple(
                    (k, v) for k, v in cast("dict[object, object]", value).items()
                )
            elif key == "reasoning_effort_budgets" and isinstance(value, list):
                converted[key] = tuple(
                    tuple(cast("list[object]", item)) if isinstance(item, list) else item
                    for item in cast("list[object]", value)
                )
            else:
                converted[key] = (
                    tuple(cast("list[object]", value)) if isinstance(value, list) else value
                )
        try:
            return cls(**converted)  # type: ignore[arg-type]  # each field is checked in __post_init__
        except TypeError as exc:
            raise ConfigError(path, "INVALID", str(exc)) from exc


def _int(value: object, path: str, minimum: int, maximum: int | None) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigError(path, "INVALID_TYPE", "must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"in [{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ConfigError(path, "OUT_OF_RANGE", f"must be {bound}, got {value}")


def _seconds(value: object, path: str, *, allow_zero: bool) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(path, "INVALID_TYPE", "must be a number of seconds")
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ConfigError(path, "OUT_OF_RANGE", f"must be {'>=' if allow_zero else '>'} 0")


def _strings(value: object, path: str) -> None:
    if not isinstance(value, tuple):
        raise ConfigError(path, "INVALID_TYPE", "must be a tuple of strings")
    for item in cast("tuple[object, ...]", value):
        if not isinstance(item, str) or not item:
            raise ConfigError(path, "INVALID", "every entry must be a non-empty string")


def _effort_budgets(value: object, path: str) -> None:
    if not isinstance(value, tuple):
        raise ConfigError(path, "INVALID_TYPE", "must be a tuple of (effort, token_budget) pairs")
    seen: set[str] = set()
    for item in cast("tuple[object, ...]", value):
        if not isinstance(item, tuple):
            raise ConfigError(path, "INVALID", "every entry must be a (effort, budget) pair")
        pair = cast("tuple[object, ...]", item)
        if len(pair) != 2:
            raise ConfigError(path, "INVALID", "every entry must be a (effort, budget) pair")
        level, budget = pair
        if not isinstance(level, str) or level not in _VALID_EFFORT_BUDGET_KEYS:
            allowed = ", ".join(sorted(_VALID_EFFORT_BUDGET_KEYS))
            raise ConfigError(
                path, "INVALID_CHOICE", f"effort must be one of {allowed}, got {level!r}"
            )
        if level in seen:
            raise ConfigError(path, "DUPLICATE", f"duplicate effort level {level!r}")
        seen.add(level)
        _int(budget, f"{path}.{level}", 0, None)


def user_config_path() -> Path:
    """Where the user's configuration file is looked for when no ``--config`` is given.

    ``%APPDATA%/ayaka/config.toml`` on Windows, ``~/Library/Application Support/ayaka/config.toml``
    on macOS, else ``$XDG_CONFIG_HOME/ayaka/config.toml`` (``~/.config`` when unset). These are
    the operating systems' own conventions, not settings: no feature is switched by an
    environment variable.
    """
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = str(Path.home() / "Library" / "Application Support")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "ayaka" / "config.toml"
