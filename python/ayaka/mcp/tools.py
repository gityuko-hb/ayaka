"""Tool-calling bindings, permission authorization, and output conversion for MCP tools.

:data:`ToolApprover` is an async callable returning an approval decision, and :func:`authorize`
fails closed: ``ask`` without an approver is a refusal. Images are represented as raw bytes plus a
MIME type so no imaging library dependency is required.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from ayaka.mcp.errors import McpPermissionError
from ayaka.mcp.types import (
    McpAudioContent,
    McpImageContent,
    McpResourceContent,
    McpToolResult,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from ayaka.core.constraints import ToolSchema

__all__ = [
    "ToolApprovalRequest",
    "ToolApprover",
    "ToolBinding",
    "ToolCallContext",
    "ToolCallback",
    "ToolFile",
    "ToolImage",
    "ToolKind",
    "ToolMetadata",
    "ToolOutput",
    "ToolPermission",
    "ToolSource",
    "authorize",
    "tool_output_from_result",
]


class ToolSource(StrEnum):
    """Where a tool comes from."""

    BUILT_IN = "built_in"
    USER = "user"
    MCP = "mcp"
    EXTERNAL = "external"


class ToolKind(StrEnum):
    """Category of a tool for permission policy and display."""

    CUSTOM = "custom"
    EXTERNAL = "external"


_RANK = {"auto": 0, "ask": 1, "deny": 2}


class ToolPermission(StrEnum):
    """Whether a tool may run: ``auto`` runs it, ``ask`` needs approval, ``deny`` refuses."""

    AUTO = "auto"
    ASK = "ask"
    DENY = "deny"

    def strictest(self, other: ToolPermission) -> ToolPermission:
        """The more restrictive of two permissions (deny over ask over auto)."""
        return self if _RANK[self.value] >= _RANK[other.value] else other


@dataclass(frozen=True, slots=True)
class ToolMetadata:
    """Display and policy facts about a tool."""

    source: ToolSource
    kind: ToolKind
    label: str


@dataclass(frozen=True, slots=True)
class ToolApprovalRequest:
    """What an approver is asked to decide."""

    approval_id: str
    session_id: str
    round: int
    tool: ToolMetadata
    arguments: Mapping[str, Any]


#: Returns whether the caller approved the tool invocation.
type ToolApprover = Callable[[ToolApprovalRequest], Awaitable[bool]]


@dataclass(frozen=True, slots=True)
class ToolCallContext:
    """Per-call context passed to a tool binding.

    ``session_id`` keys per-session state; ``permission`` and ``approver`` drive :func:`authorize`.
    """

    session_id: str | None = None
    round: int | None = None
    tool_name: str | None = None
    permission: ToolPermission | None = None
    approver: ToolApprover | None = None


@dataclass(frozen=True, slots=True)
class ToolImage:
    """An image a tool produced."""

    data: bytes
    mime_type: str


@dataclass(frozen=True, slots=True)
class ToolFile:
    """A file a tool produced, carried beside the text answer.

    ``text`` is set for readable files, ``data_base64`` for binary ones, ``error`` when the file
    was requested but not produced.
    """

    name: str
    format: str
    size_bytes: int
    mime_type: str | None = None
    text: str | None = None
    data_base64: str | None = None
    error: str | None = None

    @property
    def is_text(self) -> bool:
        """Whether the file carries readable text."""
        return self.text is not None

    @property
    def is_error(self) -> bool:
        """Whether producing the file failed."""
        return self.error is not None


@dataclass(frozen=True, slots=True)
class ToolOutput:
    """A tool's answer: text, plus images and files. ``is_error`` marks a failed run."""

    text: str
    images: tuple[ToolImage, ...] = ()
    files: tuple[ToolFile, ...] = ()
    is_error: bool = False

    @property
    def has_multimodal(self) -> bool:
        """Whether the answer carries images."""
        return bool(self.images)


#: Runs one tool: raw JSON arguments in, output out.
type ToolCallback = Callable[[str, ToolCallContext | None], Awaitable[ToolOutput]]


@dataclass(frozen=True, slots=True)
class ToolBinding:
    """A tool definition together with the callable that runs it."""

    schema: ToolSchema
    description: str
    source: ToolSource
    strict: bool
    call: ToolCallback = field(repr=False)


async def authorize(
    context: ToolCallContext | None, tool: ToolMetadata, arguments: Mapping[str, Any]
) -> None:
    """Apply the context's permission before a tool runs.

    Raises:
        McpPermissionError: Denied, or ``ask`` without an approver, or the approver said no.
    """
    if context is None or context.permission in (None, ToolPermission.AUTO):
        return
    if context.permission is ToolPermission.DENY:
        raise McpPermissionError(f"tool {tool.label!r} is denied by policy")
    if context.approver is None:
        raise McpPermissionError(f"tool {tool.label!r} needs approval and no approver is set")
    request = ToolApprovalRequest(
        approval_id=f"{context.session_id or 'session'}:{context.round or 0}:{tool.label}",
        session_id=context.session_id or "",
        round=context.round or 0,
        tool=tool,
        arguments=arguments,
    )
    if not await context.approver(request):
        raise McpPermissionError(f"tool {tool.label!r} was not approved")


def tool_output_from_result(result: McpToolResult, *, max_chars: int | None = None) -> ToolOutput:
    """Turn an MCP result into a :class:`ToolOutput`.

    The text keeps the placeholders of :meth:`McpToolResult.render`; valid base64 images are also
    attached as bytes, and audio and embedded binary resources become :class:`ToolFile` entries.
    """
    images: list[ToolImage] = []
    files: list[ToolFile] = []
    for block in result.content:
        if isinstance(block, McpImageContent):
            try:
                images.append(
                    ToolImage(base64.b64decode(block.data, validate=True), block.mime_type)
                )
            except (binascii.Error, ValueError):
                continue
        elif isinstance(block, McpAudioContent):
            files.append(
                ToolFile(
                    name="audio",
                    format=block.mime_type.rpartition("/")[2] or "bin",
                    size_bytes=len(block.data) * 3 // 4,
                    mime_type=block.mime_type,
                    data_base64=block.data,
                )
            )
        elif isinstance(block, McpResourceContent) and block.blob is not None:
            files.append(
                ToolFile(
                    name=block.uri,
                    format=(block.mime_type or "").rpartition("/")[2] or "bin",
                    size_bytes=len(block.blob) * 3 // 4,
                    mime_type=block.mime_type,
                    data_base64=block.blob,
                )
            )
    return ToolOutput(
        text=result.render(max_chars),
        images=tuple(images),
        files=tuple(files),
        is_error=result.is_error,
    )
