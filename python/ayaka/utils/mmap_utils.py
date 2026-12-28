"""Cross-platform memory-mapping advice and read-only zero-copy lease helpers.

Zero torch imports: safe to import at L0 on CPU-only installations and Windows.
"""

from __future__ import annotations

import mmap
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import TracebackType

__all__ = ["MmapLease", "advise_random", "advise_sequential", "advise_willneed"]


def advise_random(mapping: mmap.mmap) -> bool:
    """Hint to the OS virtual memory subsystem that ``mapping`` will be accessed randomly.

    Returns ``True`` when ``madvise(MADV_RANDOM)`` succeeded, ``False`` on platforms
    without ``mmap.madvise`` (such as Windows) or if the OS declined the hint.
    """
    madvise = getattr(mapping, "madvise", None)
    flag = getattr(mmap, "MADV_RANDOM", None)
    if madvise is None or flag is None:
        return False
    try:
        madvise(flag)
    except OSError:
        return False
    return True


def advise_sequential(mapping: mmap.mmap) -> bool:
    """Hint to the OS virtual memory subsystem that ``mapping`` will be read sequentially.

    Returns ``True`` when ``madvise(MADV_SEQUENTIAL)`` succeeded, ``False`` on platforms
    without ``mmap.madvise`` (such as Windows) or if the OS declined the hint.
    """
    madvise = getattr(mapping, "madvise", None)
    flag = getattr(mmap, "MADV_SEQUENTIAL", None)
    if madvise is None or flag is None:
        return False
    try:
        madvise(flag)
    except OSError:
        return False
    return True


def advise_willneed(mapping: mmap.mmap, offset: int = 0, length: int = 0) -> bool:
    """Hint that pages in ``[offset, offset + length)`` of ``mapping`` will be needed soon."""
    madvise = getattr(mapping, "madvise", None)
    flag = getattr(mmap, "MADV_WILLNEED", None)
    if madvise is None or flag is None:
        return False
    try:
        if length > 0:
            madvise(flag, offset, length)
        else:
            madvise(flag)
    except (OSError, ValueError):
        return False
    return True


class MmapLease:
    """Owns one or more read-only ``mmap.mmap`` objects backing zero-copy tensor views.

    Attach to a loaded model so mapped files stay alive for the lifetime of the tensors
    and can be released explicitly on engine shutdown.
    """

    __slots__ = ("_closed", "_mappings")

    def __init__(self, mappings: list[mmap.mmap] | tuple[mmap.mmap, ...] = ()) -> None:
        self._mappings: list[mmap.mmap] = list(mappings)
        self._closed = False

    def add(self, mapping: mmap.mmap) -> None:
        """Register an active read-only mapping under this lease."""
        if self._closed:
            raise ValueError("MmapLease is already closed")
        self._mappings.append(mapping)

    @property
    def active_count(self) -> int:
        """Number of mappings currently held open by this lease."""
        return len(self._mappings)

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` has been called."""
        return self._closed

    def close(self) -> None:
        """Close all held mappings. Safe to call multiple times."""
        if self._closed:
            return
        self._closed = True
        errors: list[Exception] = []
        while self._mappings:
            mapping = self._mappings.pop()
            try:
                mapping.close()
            except BufferError as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    def __enter__(self) -> MmapLease:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
