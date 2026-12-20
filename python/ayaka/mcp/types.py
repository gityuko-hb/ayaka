"""MCP wire values as immutable records, and the parsers that build them.

Every field is read under its camelCase MCP wire name (``isError``, ``mimeType``, ``inputSchema``,
``nextCursor``, ``protocolVersion``), and content blocks of types this client does not recognise
are preserved as :class:`McpUnknownContent` instead of failing the call.

Parsing is strict about shape (a malformed message raises
:class:`~ayaka.mcp.errors.McpProtocolError`) and tolerant about unknown extra fields.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from ayaka.mcp.errors import McpProtocolError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = [
    "PROTOCOL_VERSION_LATEST",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "McpAudioContent",
    "McpContent",
    "McpImageContent",
    "McpInitResult",
    "McpResource",
    "McpResourceContent",
    "McpResourceContents",
    "McpResourceLink",
    "McpServerCapabilities",
    "McpServerInfo",
    "McpTextContent",
    "McpToolInfo",
    "McpToolResult",
    "McpUnknownContent",
    "as_object",
    "optional_text",
    "parse_init_result",
    "parse_resource_contents",
    "parse_resources",
    "parse_tool_infos",
    "parse_tool_result",
]

#: The revision the client asks for in ``initialize``.
PROTOCOL_VERSION_LATEST: Final[str] = "2025-06-18"
#: Revisions the client can speak, newest first. A server that answers with another one is refused.
SUPPORTED_PROTOCOL_VERSIONS: Final[tuple[str, ...]] = ("2025-06-18", "2025-03-26", "2024-11-05")


# --- small, strict readers ------------------------------------------------------------------


def as_object(value: object, what: str) -> Mapping[str, Any]:
    """Return ``value`` as a JSON object or raise :class:`McpProtocolError`."""
    if not isinstance(value, dict):
        raise McpProtocolError(f"{what}: expected a JSON object, got {type(value).__name__}")
    return value  # pyright: ignore[reportUnknownVariableType]


def _as_list(value: object, what: str) -> Sequence[object]:
    if not isinstance(value, list):
        raise McpProtocolError(f"{what}: expected a JSON array, got {type(value).__name__}")
    return value  # pyright: ignore[reportUnknownVariableType]


def _text(obj: Mapping[str, Any], key: str, what: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str):
        raise McpProtocolError(f"{what}: field {key!r} must be a string")
    return value


def optional_text(obj: Mapping[str, Any], key: str) -> str | None:
    """A string field that may be absent or null; anything else counts as absent."""
    value = obj.get(key)
    return value if isinstance(value, str) else None


# --- content --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class McpTextContent:
    """A text block."""

    text: str


@dataclass(frozen=True, slots=True)
class McpImageContent:
    """A base64 image block."""

    data: str
    mime_type: str


@dataclass(frozen=True, slots=True)
class McpAudioContent:
    """A base64 audio block."""

    data: str
    mime_type: str


@dataclass(frozen=True, slots=True)
class McpResourceContent:
    """A resource embedded in a tool result: text, or a base64 blob."""

    uri: str
    text: str | None = None
    blob: str | None = None
    mime_type: str | None = None


@dataclass(frozen=True, slots=True)
class McpResourceLink:
    """A pointer to a resource the client may read with ``resources/read``."""

    uri: str
    name: str | None = None
    description: str | None = None
    mime_type: str | None = None


@dataclass(frozen=True, slots=True)
class McpUnknownContent:
    """A content block of a ``type`` this client does not know; the raw object is kept."""

    kind: str
    raw: Mapping[str, Any]


type McpContent = (
    McpTextContent
    | McpImageContent
    | McpAudioContent
    | McpResourceContent
    | McpResourceLink
    | McpUnknownContent
)


def _parse_content(raw: object) -> McpContent:
    obj = as_object(raw, "content block")
    kind = obj.get("type")
    match kind:
        case "text":
            return McpTextContent(_text(obj, "text", "text content"))
        case "image":
            return McpImageContent(
                _text(obj, "data", "image content"), _text(obj, "mimeType", "image content")
            )
        case "audio":
            return McpAudioContent(
                _text(obj, "data", "audio content"), _text(obj, "mimeType", "audio content")
            )
        case "resource":
            inner = as_object(obj.get("resource"), "embedded resource")
            return McpResourceContent(
                uri=_text(inner, "uri", "embedded resource"),
                text=optional_text(inner, "text"),
                blob=optional_text(inner, "blob"),
                mime_type=optional_text(inner, "mimeType"),
            )
        case "resource_link":
            return McpResourceLink(
                uri=_text(obj, "uri", "resource link"),
                name=optional_text(obj, "name"),
                description=optional_text(obj, "description"),
                mime_type=optional_text(obj, "mimeType"),
            )
        case _:
            return McpUnknownContent(kind if isinstance(kind, str) else "", obj)


def _render_block(block: McpContent) -> str:
    match block:
        case McpTextContent(text):
            return text
        case McpImageContent(_, mime_type):
            return f"[Image: {mime_type}]"
        case McpAudioContent(_, mime_type):
            return f"[Audio: {mime_type}]"
        case McpResourceContent(uri, text, _, _):
            return text if text is not None else f"[Resource: {uri}]"
        case McpResourceLink(uri, _, _, _):
            return f"[Resource link: {uri}]"
        case McpUnknownContent(kind, _):
            return f"[{kind or 'unknown'} content]"


@dataclass(frozen=True, slots=True)
class McpToolResult:
    """What ``tools/call`` returned.

    ``is_error`` is the server's own verdict (``isError``): the tool ran and failed. It is data
    for the model, which can read the message and retry, so it is not raised.
    """

    content: tuple[McpContent, ...]
    is_error: bool = False
    structured: Mapping[str, Any] | None = None

    def render(self, max_chars: int | None = None) -> str:
        """The result as one string: blocks joined by newlines, placeholders for binary blocks.

        With no text block, ``structuredContent`` is shown as compact JSON. ``max_chars`` cuts the
        tail and says how much was dropped, so a runaway tool cannot flood the context.
        """
        text = "\n".join(_render_block(block) for block in self.content)
        if not text and self.structured is not None:
            text = json.dumps(self.structured, separators=(",", ":"), ensure_ascii=False)
        if max_chars is not None and len(text) > max_chars:
            dropped = len(text) - max_chars
            text = f"{text[:max_chars]}\n[... {dropped} characters truncated ...]"
        return text


def parse_tool_result(raw: object) -> McpToolResult:
    """Build an :class:`McpToolResult` from a ``tools/call`` result object."""
    obj = as_object(raw, "tools/call result")
    blocks = _as_list(obj.get("content", []), "tools/call content")
    structured = obj.get("structuredContent")
    return McpToolResult(
        content=tuple(_parse_content(block) for block in blocks),
        is_error=obj.get("isError") is True,
        structured=as_object(structured, "structuredContent") if structured is not None else None,
    )


# --- tools ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class McpToolInfo:
    """A tool as a server reports it.

    Attributes:
        name: The server's own name for the tool (what ``tools/call`` takes).
        description: What the tool does, for the model.
        input_schema: JSON schema of the arguments, exactly as received.
        server_id: Which connection owns the tool; routes the call.
        server_name: The server's display name, for logs.
        title: Optional human-facing title.
    """

    name: str
    description: str | None
    input_schema: Mapping[str, Any]
    server_id: str
    server_name: str
    title: str | None = None


def parse_tool_infos(
    result: Mapping[str, Any], server_id: str, server_name: str
) -> tuple[tuple[McpToolInfo, ...], str | None]:
    """Read one ``tools/list`` page: the tools and the cursor of the next page, if any."""
    tools: list[McpToolInfo] = []
    for raw in _as_list(result.get("tools"), "tools/list tools"):
        obj = as_object(raw, "tool")
        schema = obj.get("inputSchema")
        tools.append(
            McpToolInfo(
                name=_text(obj, "name", "tool"),
                description=optional_text(obj, "description"),
                input_schema=as_object(schema, "inputSchema") if schema is not None else {},
                server_id=server_id,
                server_name=server_name,
                title=optional_text(obj, "title"),
            )
        )
    return tuple(tools), optional_text(result, "nextCursor")


# --- resources ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class McpResource:
    """A resource a server lists."""

    uri: str
    name: str
    description: str | None = None
    mime_type: str | None = None
    size: int | None = None


@dataclass(frozen=True, slots=True)
class McpResourceContents:
    """One part of a ``resources/read`` answer: text, or a base64 blob."""

    uri: str
    mime_type: str | None = None
    text: str | None = None
    blob: str | None = None


def parse_resources(result: Mapping[str, Any]) -> tuple[tuple[McpResource, ...], str | None]:
    """Read one ``resources/list`` page: the resources and the next cursor."""
    resources: list[McpResource] = []
    for raw in _as_list(result.get("resources"), "resources/list resources"):
        obj = as_object(raw, "resource")
        size = obj.get("size")
        resources.append(
            McpResource(
                uri=_text(obj, "uri", "resource"),
                name=optional_text(obj, "name") or _text(obj, "uri", "resource"),
                description=optional_text(obj, "description"),
                mime_type=optional_text(obj, "mimeType"),
                size=size if isinstance(size, int) and not isinstance(size, bool) else None,
            )
        )
    return tuple(resources), optional_text(result, "nextCursor")


def parse_resource_contents(result: Mapping[str, Any]) -> tuple[McpResourceContents, ...]:
    """Read every part of a ``resources/read`` answer."""
    parts: list[McpResourceContents] = []
    for raw in _as_list(result.get("contents"), "resources/read contents"):
        obj = as_object(raw, "resource contents")
        parts.append(
            McpResourceContents(
                uri=_text(obj, "uri", "resource contents"),
                mime_type=optional_text(obj, "mimeType"),
                text=optional_text(obj, "text"),
                blob=optional_text(obj, "blob"),
            )
        )
    return tuple(parts)


# --- initialize -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class McpServerInfo:
    """The server's name and version."""

    name: str
    version: str


@dataclass(frozen=True, slots=True)
class McpServerCapabilities:
    """Which feature groups the server declared, and whether it announces list changes."""

    tools: bool = False
    resources: bool = False
    prompts: bool = False
    logging: bool = False
    tools_list_changed: bool = False
    resources_list_changed: bool = False


@dataclass(frozen=True, slots=True)
class McpInitResult:
    """The answer to ``initialize``."""

    protocol_version: str
    capabilities: McpServerCapabilities
    server_info: McpServerInfo
    instructions: str | None = field(default=None)


def _group(capabilities: Mapping[str, Any], key: str) -> tuple[bool, bool]:
    """``(declared, listChanged)`` for one capability group."""
    group = capabilities.get(key)
    if not isinstance(group, dict):
        return False, False
    return True, group.get("listChanged") is True  # pyright: ignore[reportUnknownMemberType]


def parse_init_result(raw: object) -> McpInitResult:
    """Build an :class:`McpInitResult` from an ``initialize`` result object."""
    obj = as_object(raw, "initialize result")
    capabilities = obj.get("capabilities")
    caps: Mapping[str, Any] = (
        as_object(capabilities, "capabilities") if capabilities is not None else {}
    )
    tools, tools_changed = _group(caps, "tools")
    resources, resources_changed = _group(caps, "resources")
    info = obj.get("serverInfo")
    info_obj: Mapping[str, Any] = as_object(info, "serverInfo") if info is not None else {}
    return McpInitResult(
        protocol_version=_text(obj, "protocolVersion", "initialize result"),
        capabilities=McpServerCapabilities(
            tools=tools,
            resources=resources,
            prompts=_group(caps, "prompts")[0],
            logging=_group(caps, "logging")[0],
            tools_list_changed=tools_changed,
            resources_list_changed=resources_changed,
        ),
        server_info=McpServerInfo(
            name=optional_text(info_obj, "name") or "",
            version=optional_text(info_obj, "version") or "",
        ),
        instructions=optional_text(obj, "instructions"),
    )
