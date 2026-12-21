"""Session-store settings for stateful OpenAI Responses (``previous_response_id``).

By default sessions stay strictly in memory with bounded entry count, byte budget, and TTL so no
prompt or answer text is ever written to disk unless the user opts in via ``persist_dir``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from ayaka.configs.base import ConfigMixin
from ayaka.core.errors import ConfigError

__all__ = [
    "DEFAULT_SESSION_MAX_BYTES",
    "DEFAULT_SESSION_MAX_ENTRIES",
    "DEFAULT_SESSION_TTL_SECONDS",
    "SessionConfig",
]

_MIB: Final = 1024 * 1024
DEFAULT_SESSION_MAX_ENTRIES: Final = 256
DEFAULT_SESSION_MAX_BYTES: Final = 128 * _MIB
DEFAULT_SESSION_TTL_SECONDS: Final = 3600.0


@dataclass(frozen=True, slots=True)
class SessionConfig(ConfigMixin):
    """Bounds and persistence policy of the server's response session store.

    Attributes:
        max_sessions: Maximum stored responses kept at once; oldest LRU entries are evicted first.
        max_bytes: Approximate total serialized byte budget across all stored responses.
        ttl_seconds: Seconds a stored response remains valid before expiration.
        persist_dir: Optional directory for owner-only disk persistence (``None`` keeps everything
            in memory only).
    """

    max_sessions: int = DEFAULT_SESSION_MAX_ENTRIES
    max_bytes: int = DEFAULT_SESSION_MAX_BYTES
    ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS
    persist_dir: Path | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.max_sessions, int)  # pyright: ignore[reportUnnecessaryIsInstance]
            or isinstance(self.max_sessions, bool)
            or self.max_sessions < 1
        ):
            raise ConfigError("session.max_sessions", "OUT_OF_RANGE", "must be an integer >= 1")
        if (
            not isinstance(self.max_bytes, int)  # pyright: ignore[reportUnnecessaryIsInstance]
            or isinstance(self.max_bytes, bool)
            or self.max_bytes < 1024
        ):
            raise ConfigError("session.max_bytes", "OUT_OF_RANGE", "must be an integer >= 1024")
        if (
            not isinstance(self.ttl_seconds, (int, float))  # pyright: ignore[reportUnnecessaryIsInstance]
            or isinstance(self.ttl_seconds, bool)
            or not math.isfinite(self.ttl_seconds)
            or self.ttl_seconds <= 0
        ):
            raise ConfigError("session.ttl_seconds", "OUT_OF_RANGE", "must be a finite number > 0")
        if self.persist_dir is not None and not isinstance(self.persist_dir, Path):  # pyright: ignore[reportUnnecessaryIsInstance]
            object.__setattr__(self, "persist_dir", Path(self.persist_dir))
