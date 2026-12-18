"""Shared page ownership with delayed reuse for outstanding model steps."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, cast

from ayaka.core.errors import CapacityError, EngineError
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["ArenaStats", "BandKind", "UnifiedArena"]


class BandKind(StrEnum):
    """Logical band owning a virtual page inside :class:`UnifiedArena`."""

    GDN_STATE = "gdn_state"
    KV = "kv"
    TILE = "tile"


@dataclass(frozen=True, slots=True)
class ArenaStats:
    """Snapshot of physical page ownership."""

    capacity: int
    used_gdn: int
    used_kv: int
    used_tile: int
    pending_free: int
    free_pages: int


class UnifiedArena:
    """Python reference allocator for fixed-size physical pages.

    State grows from low addresses, cache blocks from high addresses, and
    temporary tiles prefer the middle. A virtual page identity is never reused.
    The scheduler owns the arena and serializes all mutations.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = require_int(capacity, "capacity", minimum=1)
        self._next_page = 1
        self._available = set(range(capacity))
        self._live: dict[int, tuple[BandKind, int]] = {}
        self._pending: dict[int, list[int]] = {}
        # Inclusive, disjoint ranges keep sequential callbacks in constant space.
        self._retired: list[tuple[int, int]] = []

    def resolve(self, page: int) -> int | None:
        entry = self._live.get(page)
        return entry[1] if entry is not None else None

    def acquire(self, band: BandKind, count: int) -> tuple[int, ...]:
        """Choose all physical pages before publishing any mapping."""
        require_int(count, "count", minimum=0)
        if not isinstance(cast("object", band), BandKind):
            raise TypeError("unknown page band")
        if count > len(self._available):
            raise CapacityError(f"requested {count} pages with only {len(self._available)} free")
        if not count:
            return ()
        if band is BandKind.TILE:
            middle = self.capacity // 2
            ordered = sorted(self._available, key=lambda slot: (abs(slot - middle), slot))
        else:
            ordered = sorted(self._available, reverse=band is BandKind.KV)
        slots = ordered[:count]
        pages = tuple(range(self._next_page, self._next_page + count))
        self._available.difference_update(slots)
        self._live.update({page: (band, slot) for page, slot in zip(pages, slots, strict=True)})
        self._next_page += count
        return pages

    def free(self, band: BandKind, pages: Sequence[int], *, step_id: int | None = None) -> None:
        """Reject the entire release on duplicates, stale IDs or ownership mismatch."""
        if step_id is not None:
            require_int(step_id, "step_id", minimum=0)
            if any(lo <= step_id <= hi for lo, hi in self._retired):
                raise ValueError("cannot defer release to an already processed step")
        requested = tuple(pages)
        if len(set(requested)) != len(requested):
            raise ValueError("duplicate page in release")
        slots: list[int] = []
        for page in requested:
            require_int(page, "page", minimum=1)
            entry = self._live.get(page)
            if entry is None or entry[0] is not band:
                raise ValueError(f"page {page} is not owned by this band")
            slots.append(entry[1])
        for page in requested:
            del self._live[page]
        if step_id is None:
            self._available.update(slots)
        elif slots:
            self._pending.setdefault(step_id, []).extend(slots)

    def on_step_processed(self, step_id: int) -> int:
        """Return only pages whose last reader was the completed step."""
        require_int(step_id, "step_id", minimum=0)
        start = end = step_id
        ranges: list[tuple[int, int]] = []
        for lo, hi in self._retired:
            if hi + 1 < start or lo > end + 1:
                ranges.append((lo, hi))
            else:
                start, end = min(start, lo), max(end, hi)
        ranges.append((start, end))
        self._retired = ranges
        slots = self._pending.pop(step_id, [])
        self._available.update(slots)
        return len(slots)

    def stats(self) -> ArenaStats:
        counts = Counter(band for band, _ in self._live.values())
        return ArenaStats(
            capacity=self.capacity,
            used_gdn=counts[BandKind.GDN_STATE],
            used_kv=counts[BandKind.KV],
            used_tile=counts[BandKind.TILE],
            pending_free=sum(map(len, self._pending.values())),
            free_pages=len(self._available),
        )

    def check_integrity(self) -> None:
        """Each physical page must have exactly one owner."""
        owners = [*self._available, *(slot for _, slot in self._live.values())]
        for pending in self._pending.values():
            owners.extend(pending)
        if len(owners) != self.capacity or set(owners) != set(range(self.capacity)):
            raise EngineError("physical page ownership is inconsistent")
