"""Session store for stateful OpenAI Responses (``previous_response_id``).

Defaults to :class:`InMemorySessionStore` (LRU + TTL + byte budget, zero disk retention).
When ``SessionConfig.persist_dir`` is set, :class:`DiskSessionStore` writes owner-only JSON files
(``0700`` directory, ``0600`` atomic files on POSIX) and enforces the same retention bounds across
restarts.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol, cast

from ayaka.core.multimodal import ImageInput
from ayaka.entrypoints.conversation import Conversation, ToolCall, ToolSpec, Turn

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from ayaka.configs.session import SessionConfig

__all__ = [
    "DiskSessionStore",
    "InMemorySessionStore",
    "SessionRecord",
    "SessionStore",
    "build_session_store",
    "deserialize_conversation",
    "serialize_conversation",
]

_LOG = logging.getLogger("ayaka.serve")
_SAFE_RESPONSE_ID: Final = re.compile(r"^resp_[A-Za-z0-9_-]{1,128}$")
_VALID_ROLES: Final = frozenset(("system", "user", "assistant", "tool"))


def _is_safe_id(response_id: str) -> bool:
    return bool(_SAFE_RESPONSE_ID.fullmatch(response_id))


def _serialize_turn(turn: Turn) -> dict[str, object]:
    entry: dict[str, object] = {
        "role": turn.role,
        "text": turn.text,
        "tool_calls": [
            {"id": tc.id, "name": tc.name, "arguments": dict(tc.arguments)}
            for tc in turn.tool_calls
        ],
        "tool_call_id": turn.tool_call_id,
        "name": turn.name,
        "reasoning": turn.reasoning,
    }
    if turn.images:
        entry["images"] = [
            {
                "data": base64.b64encode(img.data).decode("ascii"),
                "media_type": img.media_type,
            }
            for img in turn.images
        ]
    return entry


def serialize_conversation(conversation: Conversation) -> dict[str, object]:
    """Convert a :class:`Conversation` into a JSON-serializable dict preserving exact ordering."""
    return {
        "system": conversation.system,
        "turns": [_serialize_turn(turn) for turn in conversation.turns],
        "tools": [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": dict(tool.parameters),
            }
            for tool in conversation.tools
        ],
    }


def deserialize_conversation(raw: Mapping[str, Any]) -> Conversation:
    """Rebuild a :class:`Conversation` from :func:`serialize_conversation` output."""
    system_val = raw.get("system")
    system = system_val if isinstance(system_val, str) else None
    turns: list[Turn] = []
    raw_turns = raw.get("turns")
    if isinstance(raw_turns, list):
        for item in cast("list[Any]", raw_turns):
            if not isinstance(item, dict):
                continue
            entry = cast("dict[str, Any]", item)
            role = entry.get("role")
            if not isinstance(role, str) or role not in _VALID_ROLES:
                continue
            calls: list[ToolCall] = []
            raw_calls = entry.get("tool_calls")
            if isinstance(raw_calls, list):
                for call in cast("list[Any]", raw_calls):
                    if not isinstance(call, dict):
                        continue
                    call_obj = cast("dict[str, Any]", call)
                    args = call_obj.get("arguments")
                    calls.append(
                        ToolCall(
                            id=str(call_obj.get("id", "")),
                            name=str(call_obj.get("name", "")),
                            arguments=cast("dict[str, object]", args)
                            if isinstance(args, dict)
                            else {},
                        )
                    )
            images: list[ImageInput] = []
            raw_images = entry.get("images")
            if isinstance(raw_images, list):
                for img in cast("list[Any]", raw_images):
                    if not isinstance(img, dict):
                        continue
                    img_obj = cast("dict[str, Any]", img)
                    raw_b64 = img_obj.get("data")
                    media_type = img_obj.get("media_type")
                    if isinstance(raw_b64, str) and isinstance(media_type, str):
                        images.append(
                            ImageInput(
                                data=base64.b64decode(raw_b64.encode("ascii")),
                                media_type=media_type,
                            )
                        )
            turns.append(
                Turn(
                    role=role,
                    text=str(entry.get("text", "")),
                    tool_calls=tuple(calls),
                    tool_call_id=entry["tool_call_id"]
                    if isinstance(entry.get("tool_call_id"), str)
                    else None,
                    name=entry["name"] if isinstance(entry.get("name"), str) else None,
                    reasoning=entry["reasoning"]
                    if isinstance(entry.get("reasoning"), str)
                    else None,
                    images=tuple(images),
                )
            )
    tools: list[ToolSpec] = []
    raw_tools = raw.get("tools")
    if isinstance(raw_tools, list):
        for item in cast("list[Any]", raw_tools):
            if not isinstance(item, dict):
                continue
            spec = cast("dict[str, Any]", item)
            params = spec.get("parameters")
            tools.append(
                ToolSpec(
                    name=str(spec.get("name", "")),
                    description=spec["description"]
                    if isinstance(spec.get("description"), str)
                    else None,
                    parameters=cast("dict[str, object]", params)
                    if isinstance(params, dict)
                    else {},
                )
            )
    return Conversation(system=system, turns=tuple(turns), tools=tuple(tools))


@dataclass(frozen=True, slots=True)
class SessionRecord:
    """One stored OpenAI Responses turn with its full cumulative :class:`Conversation`."""

    response_id: str
    previous_response_id: str | None
    model: str
    conversation: Conversation
    response_body: Mapping[str, object]
    prompt_tokens: int
    created_at: float
    expires_at: float
    byte_size: int
    encoded_bytes: bytes | None = field(default=None, repr=False, compare=False)

    def to_json_dict(self) -> dict[str, object]:
        """Serialize for persistence or byte-size accounting."""
        return {
            "response_id": self.response_id,
            "previous_response_id": self.previous_response_id,
            "model": self.model,
            "conversation": serialize_conversation(self.conversation),
            "response_body": dict(self.response_body),
            "prompt_tokens": self.prompt_tokens,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
        }

    def serialized_bytes(self) -> bytes:
        """Return cached UTF-8 JSON bytes for disk persistence without double-encoding."""
        if self.encoded_bytes is not None:
            return self.encoded_bytes
        return json.dumps(self.to_json_dict(), separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )

    @classmethod
    def build(
        cls,
        *,
        response_id: str,
        previous_response_id: str | None,
        model: str,
        conversation: Conversation,
        response_body: Mapping[str, object],
        prompt_tokens: int,
        created_at: float,
        ttl_seconds: float,
    ) -> SessionRecord:
        """Create a :class:`SessionRecord` with accurate serialized byte accounting."""
        expires_at = created_at + ttl_seconds
        payload = {
            "response_id": response_id,
            "previous_response_id": previous_response_id,
            "model": model,
            "conversation": serialize_conversation(conversation),
            "response_body": dict(response_body),
            "prompt_tokens": prompt_tokens,
            "created_at": created_at,
            "expires_at": expires_at,
        }
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return cls(
            response_id=response_id,
            previous_response_id=previous_response_id,
            model=model,
            conversation=conversation,
            response_body=dict(response_body),
            prompt_tokens=prompt_tokens,
            created_at=created_at,
            expires_at=expires_at,
            byte_size=len(encoded),
            encoded_bytes=encoded,
        )

    @classmethod
    def from_json_dict(cls, raw: Mapping[str, Any], *, byte_size: int) -> SessionRecord:
        """Deserialize a persisted :class:`SessionRecord`."""
        conv_raw = raw.get("conversation")
        body_raw = raw.get("response_body")
        return cls(
            response_id=str(raw["response_id"]),
            previous_response_id=raw["previous_response_id"]
            if isinstance(raw.get("previous_response_id"), str)
            else None,
            model=str(raw["model"]),
            conversation=deserialize_conversation(
                cast("dict[str, Any]", conv_raw) if isinstance(conv_raw, dict) else {}
            ),
            response_body=dict(cast("dict[str, object]", body_raw))
            if isinstance(body_raw, dict)
            else {},
            prompt_tokens=int(raw.get("prompt_tokens", 0)),
            created_at=float(raw["created_at"]),
            expires_at=float(raw["expires_at"]),
            byte_size=byte_size,
        )


class SessionStore(Protocol):
    """Contract for storing and retrieving stateful response sessions."""

    @property
    def ttl_seconds(self) -> float:
        """Configured time-to-live in seconds."""
        ...

    @property
    def count(self) -> int:
        """Number of currently retained sessions."""
        ...

    @property
    def total_bytes(self) -> int:
        """Approximate total bytes across all retained sessions."""
        ...

    def get(self, response_id: str) -> SessionRecord | None:
        """Return the active record for ``response_id``, or ``None`` if absent or expired."""
        ...

    def put(self, record: SessionRecord) -> bool:
        """Store ``record``, evicting expired/LRU entries; returns whether it was stored."""
        ...

    def delete(self, response_id: str) -> bool:
        """Remove ``response_id`` if present; return whether an entry was deleted."""
        ...

    def close(self) -> None:
        """Release any resources held by the store."""
        ...


class InMemorySessionStore:
    """Bounded LRU + TTL in-memory session store (zero disk writes)."""

    def __init__(self, config: SessionConfig, *, clock: Callable[[], float] = time.time) -> None:
        self._config = config
        self._clock = clock
        self._entries: OrderedDict[str, SessionRecord] = OrderedDict()
        self._bytes = 0

    @property
    def ttl_seconds(self) -> float:
        return self._config.ttl_seconds

    @property
    def count(self) -> int:
        self._prune_expired()
        return len(self._entries)

    @property
    def total_bytes(self) -> int:
        self._prune_expired()
        return self._bytes

    def _remove(self, response_id: str) -> SessionRecord | None:
        existing = self._entries.pop(response_id, None)
        if existing is not None:
            self._bytes -= existing.byte_size
        return existing

    def _prune_expired(self) -> list[str]:
        now = self._clock()
        expired = [rid for rid, rec in self._entries.items() if now >= rec.expires_at]
        for rid in expired:
            self._remove(rid)
        return expired

    def get(self, response_id: str) -> SessionRecord | None:
        if not _is_safe_id(response_id):
            return None
        record = self._entries.get(response_id)
        if record is None:
            return None
        if self._clock() >= record.expires_at:
            self._remove(response_id)
            return None
        self._entries.move_to_end(response_id)
        return record

    def put(self, record: SessionRecord) -> bool:
        if not _is_safe_id(record.response_id):
            return False
        self._prune_expired()
        if self._clock() >= record.expires_at:
            return False
        if record.byte_size > self._config.max_bytes:
            _LOG.warning(
                "skipping session %s: %d bytes exceeds session_max_bytes (%d)",
                record.response_id,
                record.byte_size,
                self._config.max_bytes,
            )
            return False
        self._remove(record.response_id)
        while self._entries and (
            len(self._entries) >= self._config.max_sessions
            or self._bytes + record.byte_size > self._config.max_bytes
        ):
            _, oldest = self._entries.popitem(last=False)
            self._bytes -= oldest.byte_size
        stored_record = (
            replace(record, encoded_bytes=None) if record.encoded_bytes is not None else record
        )
        self._entries[record.response_id] = stored_record
        self._bytes += stored_record.byte_size
        return True

    def delete(self, response_id: str) -> bool:
        if not _is_safe_id(response_id):
            return False
        existing = self._remove(response_id)
        if existing is None:
            return False
        return self._clock() < existing.expires_at

    def close(self) -> None:
        self._entries.clear()
        self._bytes = 0


def _chmod_private(path: Path, mode: int) -> None:
    if os.name == "posix":
        path.chmod(mode)


class DiskSessionStore(InMemorySessionStore):
    """Opt-in owner-only disk-backed session store with in-memory LRU index.

    Files live at ``<persist_dir>/<response_id>.json`` with ``0700`` directory permissions and
    ``0600`` atomic file writes on POSIX.
    """

    def __init__(self, config: SessionConfig, *, clock: Callable[[], float] = time.time) -> None:
        super().__init__(config, clock=clock)
        if config.persist_dir is None:
            raise ValueError("DiskSessionStore requires SessionConfig.persist_dir")
        self._dir = config.persist_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        _chmod_private(self._dir, 0o700)
        self._load_existing()

    def _path(self, response_id: str) -> Path:
        return self._dir / f"{response_id}.json"

    def _unlink(self, response_id: str) -> None:
        self._path(response_id).unlink(missing_ok=True)

    def _load_existing(self) -> None:
        now = self._clock()
        for tmp_path in self._dir.glob(".resp_*.tmp"):
            if tmp_path.is_symlink() or tmp_path.is_dir():
                continue
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                continue
        loaded: list[SessionRecord] = []
        for path in sorted(self._dir.glob("resp_*.json")):
            if path.is_symlink():
                continue
            try:
                if not path.is_file():
                    continue
                if path.stat().st_size > self._config.max_bytes:
                    continue
                raw_bytes = path.read_bytes()
                data = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(data, dict):
                    continue
                record = SessionRecord.from_json_dict(
                    cast("dict[str, Any]", data), byte_size=len(raw_bytes)
                )
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if (
                not _is_safe_id(record.response_id)
                or record.response_id != path.stem
                or now >= record.expires_at
            ):
                path.unlink(missing_ok=True)
                continue
            loaded.append(record)
        loaded.sort(key=lambda rec: rec.created_at)
        for record in loaded:
            super().put(record)
        # Clean up any files evicted during initial quota enforcement.
        kept = set(self._entries)
        for record in loaded:
            if record.response_id not in kept:
                self._unlink(record.response_id)

    def _prune_expired(self) -> list[str]:
        expired = super()._prune_expired()
        for rid in expired:
            self._unlink(rid)
        return expired

    def get(self, response_id: str) -> SessionRecord | None:
        had_entry = response_id in self._entries
        record = super().get(response_id)
        if had_entry and record is None:
            self._unlink(response_id)
        return record

    def put(self, record: SessionRecord) -> bool:
        if not _is_safe_id(record.response_id):
            return False
        self._prune_expired()
        if self._clock() >= record.expires_at:
            return False
        if record.byte_size > self._config.max_bytes:
            _LOG.warning(
                "skipping session %s: %d bytes exceeds session_max_bytes (%d)",
                record.response_id,
                record.byte_size,
                self._config.max_bytes,
            )
            return False
        encoded = record.serialized_bytes()
        handle, tmp_name = tempfile.mkstemp(
            dir=self._dir, prefix=f".{record.response_id}.", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(encoded)
            _chmod_private(tmp_path, 0o600)
            tmp_path.replace(self._path(record.response_id))
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        trimmed = (
            replace(record, encoded_bytes=None) if record.encoded_bytes is not None else record
        )
        before = set(self._entries)
        stored = super().put(trimmed)
        after = set(self._entries)
        for evicted in before - after:
            if evicted != record.response_id:
                self._unlink(evicted)
        if not stored:
            self._unlink(record.response_id)
        return stored

    def delete(self, response_id: str) -> bool:
        deleted = super().delete(response_id)
        if _is_safe_id(response_id):
            self._unlink(response_id)
        return deleted

    def close(self) -> None:
        # Preserve persisted files on disk while releasing in-memory index.
        self._entries.clear()
        self._bytes = 0


def build_session_store(
    config: SessionConfig, *, clock: Callable[[], float] = time.time
) -> SessionStore:
    """Create the configured :class:`SessionStore` (in-memory unless ``persist_dir`` is set)."""
    if config.persist_dir is not None:
        return DiskSessionStore(config, clock=clock)
    return InMemorySessionStore(config, clock=clock)
