"""Cross-platform memory-mapping advice and read-only zero-copy lease helpers.

Zero torch imports: safe to import at L0 on CPU-only installations and Windows.
"""

from __future__ import annotations

import mmap
from typing import TYPE_CHECKING

from ayaka.utils.math_utils import align_down, align_up

if TYPE_CHECKING:
    from types import TracebackType

__all__ = [
    "MmapLease",
    "advise_dontneed",
    "advise_dontneed_range",
    "advise_normal",
    "advise_random",
    "advise_sequential",
    "advise_willneed",
]


def advise_normal(mapping: mmap.mmap) -> bool:
    """Hint to the OS virtual memory subsystem to use default read-ahead on ``mapping``."""
    madvise = getattr(mapping, "madvise", None)
    flag = getattr(mmap, "MADV_NORMAL", None)
    if madvise is None or flag is None:
        return False
    try:
        madvise(flag)
    except OSError:
        return False
    return True


def advise_dontneed(mapping: mmap.mmap, offset: int = 0, length: int = 0) -> bool:
    """Hint that pages in ``[offset, offset + length)`` of ``mapping`` may be dropped."""
    madvise = getattr(mapping, "madvise", None)
    flag = getattr(mmap, "MADV_DONTNEED", None)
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


def advise_dontneed_range(
    mapping: mmap.mmap,
    byte_start: int,
    byte_end: int,
    *,
    page_size: int = 4096,
) -> int:
    """Drop only complete OS pages strictly inside ``[byte_start, byte_end)``.

    Shrinks the range inward to ``[align_up(byte_start, page_size), align_down(byte_end,
    page_size))`` so neighboring experts sharing boundary pages are never evicted.
    Returns the number of bytes advised, or ``0`` if no full page lies inside or madvise failed.
    """
    if byte_end <= byte_start or page_size <= 0:
        return 0
    aligned_start = align_up(byte_start, page_size)
    aligned_end = align_down(byte_end, page_size)
    span = aligned_end - aligned_start
    if span <= 0:
        return 0
    return span if advise_dontneed(mapping, aligned_start, span) else 0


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

    __slots__ = ("_closed", "_expert_regions", "_mappings")

    def __init__(self, mappings: list[mmap.mmap] | tuple[mmap.mmap, ...] = ()) -> None:
        self._mappings: list[mmap.mmap] = list(mappings)
        self._expert_regions: dict[int, tuple[mmap.mmap, int, int]] = {}
        self._closed = False

    def register_expert_slab_region(
        self, layer: int, mapping: mmap.mmap, base_offset: int, slab_bytes: int
    ) -> None:
        """Record the mapped byte range of ``layer``'s expert slab for ``MADV_DONTNEED``."""
        if self._closed:
            raise ValueError("MmapLease is already closed")
        self._expert_regions[layer] = (mapping, base_offset, slab_bytes)

    def release_expert_pages(self, layer: int, expert_id: int, *, page_size: int = 4096) -> int:
        """Drop full OS pages belonging exclusively to ``(layer, expert_id)``."""
        if self._closed:
            return 0
        region = self._expert_regions.get(layer)
        if region is None or expert_id < 0:
            return 0
        mapping, base_offset, slab_bytes = region
        start = base_offset + expert_id * slab_bytes
        return advise_dontneed_range(mapping, start, start + slab_bytes, page_size=page_size)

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
        self._expert_regions.clear()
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
