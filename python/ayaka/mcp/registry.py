"""The set of tools the client exposes, as one immutable snapshot.

A :class:`ToolRegistry` is built from the per-server tool lists and swapped in with one
assignment, so concurrent readers always observe a complete snapshot.

Properties that matter to a serving engine:

* **Deterministic order.** Tools are sorted by exposed name so rendered tool prompts keep a
  stable prefix for KV prefix caching across runs and servers.
* **Stable names.** ``<prefix>_<tool>``, characters outside ``[A-Za-z0-9_-]`` replaced, at most 64
  characters (the limit of OpenAI-style APIs); longer names are truncated with a deterministic
  hash suffix so they stay unique and reproducible.
* **Explicit collisions.** If two servers expose the same name, the server listed first wins and
  the dropped tool is recorded in :attr:`ToolRegistry.conflicts`.
* **Prompt fingerprint.** :attr:`ToolRegistry.fingerprint` hashes what the model sees (names,
  descriptions, schemas), so a session layer can detect when the rendered tool list changed.
* **Complete JSON schema.** The entire ``inputSchema`` is preserved (``type: object`` added when
  missing) and checked conservatively for constrained-decoding compatibility.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

from ayaka.core.constraints import MAX_SCHEMA_BYTES, ToolSchema

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

    from ayaka.mcp.config import McpServerConfig
    from ayaka.mcp.types import McpToolInfo

__all__ = [
    "MAX_TOOL_NAME_CHARS",
    "RegisteredTool",
    "ToolConflict",
    "ToolRegistry",
    "exposed_tool_name",
    "is_strict_compatible",
    "normalize_input_schema",
]

#: Longest tool name OpenAI-style APIs accept.
MAX_TOOL_NAME_CHARS: Final = 64
_UNSAFE: Final = re.compile(r"[^A-Za-z0-9_-]+")


def exposed_tool_name(prefix: str | None, tool_name: str) -> str:
    """The name the model sees for ``tool_name`` on a server with ``prefix``."""
    base = _UNSAFE.sub("_", tool_name) or "tool"
    name = f"{prefix}_{base}" if prefix else base
    if len(name) > MAX_TOOL_NAME_CHARS:
        digest = hashlib.sha256(name.encode()).hexdigest()[:8]
        name = f"{name[: MAX_TOOL_NAME_CHARS - 9]}_{digest}"
    return name


def normalize_input_schema(raw: Mapping[str, Any]) -> dict[str, Any]:
    """A private, JSON-clean copy of ``inputSchema`` that is always an object schema."""
    schema: dict[str, Any] = json.loads(json.dumps(raw)) if raw else {}
    if not schema:
        return {"type": "object", "properties": {}}
    if "type" not in schema and "properties" in schema:
        schema = {"type": "object", **schema}
    return schema


def is_strict_compatible(schema: Mapping[str, Any]) -> bool:
    """Whether the arguments may be constrained to ``schema`` during decoding.

    A conservative check, not a proof: the root must be an object schema, the schema must fit the
    request limit, and every ``$ref`` must point inside the document. A schema that fails is still
    offered to the model; it just is not enforced.
    """
    if schema.get("type") != "object":
        return False
    if len(json.dumps(schema, separators=(",", ":"))) > MAX_SCHEMA_BYTES:
        return False
    stack: list[object] = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            node_dict = cast("dict[str, Any]", node)
            ref = node_dict.get("$ref")
            if isinstance(ref, str) and not ref.startswith("#"):
                return False
            stack.extend(node_dict.values())
        elif isinstance(node, list):
            stack.extend(cast("list[Any]", node))
    return True


@dataclass(frozen=True, slots=True)
class RegisteredTool:
    """One tool as the model sees it, with the way back to its server.

    Attributes:
        name: The exposed name.
        description: The tool's description.
        schema: Name and JSON schema, in the form the structured-output layer takes.
        strict: Whether the schema may be enforced by constrained decoding.
        info: The server's own record (original name, server id).
    """

    name: str
    description: str
    schema: ToolSchema
    strict: bool
    info: McpToolInfo


@dataclass(frozen=True, slots=True)
class ToolConflict:
    """A tool left out because another server already owns its exposed name."""

    name: str
    kept_server_id: str
    dropped_server_id: str
    dropped_tool: str


class ToolRegistry:
    """An immutable, name-sorted set of :class:`RegisteredTool`."""

    __slots__ = ("_by_name", "_ordered", "conflicts", "fingerprint")

    def __init__(
        self, tools: Iterable[RegisteredTool], conflicts: Sequence[ToolConflict] = ()
    ) -> None:
        ordered = tuple(sorted(tools, key=lambda tool: tool.name))
        self._ordered = ordered
        self._by_name = {tool.name: tool for tool in ordered}
        #: Tools dropped because of a name collision.
        self.conflicts: tuple[ToolConflict, ...] = tuple(conflicts)
        #: SHA-256 of the canonical (name, description, schema) list; changes with the prompt.
        self.fingerprint = _fingerprint(ordered)

    @classmethod
    def build(
        cls, entries: Iterable[tuple[McpServerConfig, Sequence[McpToolInfo]]]
    ) -> ToolRegistry:
        """Build from ``(server config, its tools)`` pairs in priority order."""
        owner: dict[str, RegisteredTool] = {}
        conflicts: list[ToolConflict] = []
        for config, tools in entries:
            for info in tools:
                name = exposed_tool_name(config.tool_prefix, info.name)
                existing = owner.get(name)
                if existing is not None:
                    if (
                        existing.info.server_id == info.server_id
                        and existing.info.name == info.name
                    ):
                        continue  # the same server listed the tool twice
                    conflicts.append(
                        ToolConflict(name, existing.info.server_id, info.server_id, info.name)
                    )
                    continue
                parameters = normalize_input_schema(info.input_schema)
                owner[name] = RegisteredTool(
                    name=name,
                    description=info.description or "",
                    schema=ToolSchema(name, parameters),
                    strict=is_strict_compatible(parameters),
                    info=info,
                )
        return cls(owner.values(), conflicts)

    def get(self, name: str) -> RegisteredTool | None:
        """The tool exposed as ``name``, or ``None``."""
        return self._by_name.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    def __len__(self) -> int:
        return len(self._ordered)

    def __iter__(self) -> Iterator[RegisteredTool]:
        return iter(self._ordered)

    @property
    def names(self) -> tuple[str, ...]:
        """Exposed names, sorted."""
        return tuple(tool.name for tool in self._ordered)

    def schemas(self) -> tuple[ToolSchema, ...]:
        """The schemas in registry order, ready for a tool-call constraint."""
        return tuple(tool.schema for tool in self._ordered)

    def for_server(self, server_id: str) -> tuple[RegisteredTool, ...]:
        """The tools that belong to one server."""
        return tuple(tool for tool in self._ordered if tool.info.server_id == server_id)


def _fingerprint(tools: Iterable[RegisteredTool]) -> str:
    payload = [[tool.name, tool.description, tool.schema.parameters] for tool in tools]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()
