"""Access control, loopback checks, and Origin validation for Ayaka's local MCP server.

Security posture:

* Read-only diagnostic tools (``plan``, ``doctor``, ``status``, ``connect`` in ``show``/``check``
  mode) require the normal transport authentication (``--api-key`` if configured; non-loopback HTTP
  without any key is refused).
* Write and control tools (``stop``, ``connect`` in ``write`` mode, ``bench``) are disabled unless
  explicitly opted in (``allow_write=True``). Over HTTP they additionally require a valid
  ``--admin-api-key`` checked in constant time.
* HTTP requests carrying an ``Origin`` header from an untrusted origin are rejected with 403 to
  prevent browser DNS-rebinding and CSRF attacks against a loopback server.
"""

from __future__ import annotations

import hmac
import ipaddress
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit

from ayaka.mcp.errors import McpPermissionError

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "McpAccessPolicy",
    "ToolAccessLevel",
    "is_allowed_origin",
    "is_loopback_address",
]


class ToolAccessLevel(StrEnum):
    """Access tier required to invoke an MCP tool."""

    READ = "read"
    WRITE_CONTROL = "write_control"


def is_loopback_address(host: str | None) -> bool:
    """Whether ``host`` names a loopback interface (``localhost``, ``127.0.0.0/8``, ``::1``)."""
    if not host:
        return False
    cleaned = host.strip().lower()
    bracketed = cleaned.startswith("[") and cleaned.endswith("]")
    if bracketed:
        cleaned = cleaned[1:-1]
    elif cleaned == "localhost":
        return True
    if "%" in cleaned:
        base, zone = cleaned.split("%", 1)
        # RFC 4007 zone IDs apply only to IPv6 literals, never hostnames or IPv4 addresses.
        if ":" not in base or not zone or any(ch in zone for ch in ("%", "/", "\\", "?")):
            return False
        cleaned = base
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return False
    if bracketed and not isinstance(addr, ipaddress.IPv6Address):
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return addr.is_loopback


def is_allowed_origin(origin: str, allowed_origins: tuple[str, ...]) -> bool:
    """Whether ``origin`` may call the loopback HTTP MCP endpoint.

    Wildcard ``"*"`` is intentionally ignored so ``--cors-origin '*'`` never disables
    browser DNS-rebinding / CSRF protection on ``/mcp``.
    """
    if origin != "*" and origin in allowed_origins:
        return True
    if not origin or origin != origin.strip() or any(ch.isspace() for ch in origin):
        return False
    try:
        parts = urlsplit(origin)
        _ = parts.port
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not parts.hostname or not parts.netloc:
        return False
    if (
        parts.username is not None
        or parts.password is not None
        or parts.path
        or parts.query
        or parts.fragment
    ):
        return False
    _, _, rest = origin.partition("://")
    if any(ch in rest for ch in ("@", "/", "?", "#", "\\")):
        return False
    return is_loopback_address(parts.hostname)


@runtime_checkable
class _MultiHeaders(Protocol):
    def getall(self, key: str) -> list[str]: ...


def _headers_all(headers: Mapping[str, str], target: str) -> list[str]:
    if isinstance(headers, _MultiHeaders):
        try:
            return list(headers.getall(target))
        except KeyError:
            return []
    target_lower = target.lower()
    return [value for key, value in headers.items() if key.lower() == target_lower]


def _host_hostname(host_header: str) -> str | None:
    cleaned = host_header.strip()
    if (
        not cleaned
        or any(ch in cleaned for ch in ("@", "/", "?", "#", "\\"))
        or any(ch.isspace() for ch in cleaned)
    ):
        return None
    try:
        parts = urlsplit(f"http://{cleaned}")
        _ = parts.port
    except ValueError:
        return None
    if (
        parts.username is not None
        or parts.password is not None
        or parts.path
        or parts.query
        or parts.fragment
    ):
        return None
    return parts.hostname


def _header(headers: Mapping[str, str], target: str) -> str | None:
    target_lower = target.lower()
    for key, value in headers.items():
        if key.lower() == target_lower:
            return value
    return None


def _bearer(headers: Mapping[str, str]) -> str | None:
    raw = _header(headers, "authorization")
    if not raw:
        return None
    scheme, _, value = raw.partition(" ")
    return value.strip() if scheme.lower() == "bearer" and value.strip() else None


def _matches(offered: str | None, expected: str | None) -> bool:
    if offered is None or expected is None:
        return False
    return hmac.compare_digest(offered.encode("utf-8"), expected.encode("utf-8"))


@dataclass(frozen=True, slots=True)
class McpAccessPolicy:
    """Fail-closed access policy enforced on every MCP transport request and tool call.

    Attributes:
        transport: ``"stdio"`` or ``"http"``.
        allow_write: Whether write/control tools (``stop``, ``connect(write)``, ``bench``) are
            enabled at all.
        api_key: Optional API key required on HTTP requests. Never printed.
        admin_api_key: Admin key required for HTTP write/control tools. Never printed.
        allowed_origins: Additional trusted browser ``Origin`` values beyond loopback.
    """

    transport: Literal["stdio", "http"] = "stdio"
    allow_write: bool = False
    api_key: str | None = field(default=None, repr=False)
    admin_api_key: str | None = field(default=None, repr=False)
    allowed_origins: tuple[str, ...] = ()

    def authorize_http_request(
        self, headers: Mapping[str, str], *, remote_is_loopback: bool
    ) -> None:
        """Validate origin, host, reachability, and transport auth on an HTTP MCP request.

        Raises:
            McpPermissionError: With ``context["http_status"]`` set to ``401`` (missing/invalid
                credentials) or ``403`` (untrusted origin, host, or unauthenticated remote peer).
        """
        origins = _headers_all(headers, "origin")
        if len(origins) > 1:
            raise McpPermissionError(
                "MCP HTTP rejected duplicate Origin headers",
                context={"http_status": 403, "reason": "untrusted_origin"},
            )
        for origin in origins:
            if not is_allowed_origin(origin, self.allowed_origins):
                raise McpPermissionError(
                    f"MCP HTTP rejected untrusted Origin header: {origin!r}",
                    context={"http_status": 403, "reason": "untrusted_origin"},
                )
        if remote_is_loopback and self.api_key is None:
            hosts = _headers_all(headers, "host")
            if len(hosts) != 1 or not is_loopback_address(_host_hostname(hosts[0])):
                raise McpPermissionError(
                    f"MCP HTTP rejected missing, duplicate, or non-loopback Host header: {hosts!r}",
                    context={"http_status": 403, "reason": "untrusted_host"},
                )
        if not remote_is_loopback and self.api_key is None and self.admin_api_key is None:
            raise McpPermissionError(
                "non-loopback MCP HTTP access requires --api-key or --admin-api-key",
                context={"http_status": 403, "reason": "non_loopback_unauthenticated"},
            )
        if self.api_key is None and (remote_is_loopback or self.admin_api_key is None):
            return
        bearer = _bearer(headers)
        offered_api = _header(headers, "x-api-key") or bearer
        offered_admin = _header(headers, "x-admin-api-key") or bearer
        if (self.api_key is not None and _matches(offered_api, self.api_key)) or _matches(
            offered_admin, self.admin_api_key
        ):
            return
        raise McpPermissionError(
            "a valid API key is required for MCP HTTP access",
            context={"http_status": 401, "reason": "invalid_api_key"},
        )

    def authorize_tool(
        self,
        tool_name: str,
        level: ToolAccessLevel,
        headers: Mapping[str, str] | None = None,
        *,
        remote_is_loopback: bool = True,
    ) -> None:
        """Check whether the caller may invoke ``tool_name`` at access tier ``level``.

        Raises:
            McpPermissionError: When write/control access is disabled or unauthorized.
        """
        if level is ToolAccessLevel.READ:
            return
        if not self.allow_write:
            raise McpPermissionError(
                f"tool {tool_name!r} requires write/control access "
                "(--mcp-allow-write / --allow-write)",
                context={"http_status": 403, "reason": "write_disabled"},
            )
        if self.transport == "stdio":
            return
        if self.admin_api_key is None:
            raise McpPermissionError(
                f"HTTP control tool {tool_name!r} requires --admin-api-key",
                context={"http_status": 403, "reason": "admin_key_unconfigured"},
            )
        hdrs = headers or {}
        offered = _header(hdrs, "x-admin-api-key") or _bearer(hdrs)
        if not _matches(offered, self.admin_api_key):
            raise McpPermissionError(
                f"HTTP control tool {tool_name!r} requires a valid admin API key",
                context={"http_status": 401, "reason": "invalid_admin_key"},
            )
