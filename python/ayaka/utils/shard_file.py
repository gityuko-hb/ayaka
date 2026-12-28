"""Positioned reads of a file that must not change while it is read."""

from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING

from ayaka.core.errors import ModelLoadError

if TYPE_CHECKING:
    from pathlib import Path
    from types import TracebackType

__all__ = ["ShardFile"]


class ShardFile:
    """One checkpoint file, open for positioned reads and refused once it changed.

    Args:
        path: The file.
        size: The bytes it had when its header was read, if that was before now.

    Raises:
        ModelLoadError: If the file cannot be opened or no longer has ``size`` bytes.
    """

    def __init__(self, path: Path, *, size: int | None = None) -> None:
        self.path = path
        try:
            self._file = path.open("rb", buffering=0)
        except OSError as exc:
            raise ModelLoadError(
                f"{path}: cannot open the file: {exc}", context={"path": str(path)}
            ) from exc
        self._identity = self._state()
        self._lock = threading.Lock()
        if size is not None and self._identity[0] != size:
            self.close()
            raise ModelLoadError(
                f"{path}: the file is now {self._identity[0]} bytes but its header was read at "
                f"{size}; it changed after it was opened",
                context={"path": str(path)},
            )

    def _state(self) -> tuple[int, int]:
        status = os.fstat(self._file.fileno())
        return status.st_size, status.st_mtime_ns

    def read_into(self, view: memoryview, offset: int) -> None:
        """Fill ``view`` from ``offset``; raises ``OSError`` for a short or changed file."""
        if self._state() != self._identity:
            raise OSError("the file changed after it was opened")
        done = 0
        while done < len(view):
            if hasattr(os, "preadv"):
                count = os.preadv(self._file.fileno(), [view[done:]], offset + done)
            else:  # Windows has no positioned read
                with self._lock:
                    self._file.seek(offset + done)
                    count = self._file.readinto(view[done:]) or 0
            if count <= 0:
                raise OSError(f"the file ends at byte {offset + done}")
            done += count

    def close(self) -> None:
        """Close the file. Safe to call twice."""
        self._file.close()

    def __enter__(self) -> ShardFile:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
