"""Unified Two-Ended Physical Arena (GDN_STATE low-end up, KV high-end down, TILE middle).

Pure-Python 1-to-1 counterpart of ``rust/crates/ayaka-core/src/arena.rs`` with:
- Virtual-to-physical (``v2p``) and physical-to-virtual (``p2v``) bidirectional maps,
- Min/max hole heaps per band,
- WAR-safe deferred physical freeing for async-overlap scheduling (``free(..., fwd_id=...)`` ->
  ``on_step_processed(fwd_id)``),
- Fail-fast :class:`~ayaka.core.errors.CapacityError` before mutating any state,
- Bounded lazy compaction (``flush_opportunistic``) that skips ``TILE`` and unretired steps.

Importing this module does not import torch.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, cast

from ayaka.core.errors import CapacityError, EngineError
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["ArenaStats", "BandKind", "MoveOp", "UnifiedArena"]


class BandKind(StrEnum):
    """Logical band owning a virtual page inside :class:`UnifiedArena`."""

    GDN_STATE = "gdn_state"
    KV = "kv"
    TILE = "tile"


@dataclass(frozen=True, slots=True)
class MoveOp:
    """One physical page copy instruction produced by :meth:`UnifiedArena.flush_opportunistic`."""

    vpage: int
    src_phys: int
    dst_phys: int


@dataclass(frozen=True, slots=True)
class ArenaStats:
    """Occupancy, frontier, and deferred-free snapshot of a :class:`UnifiedArena`."""

    capacity: int
    used_gdn: int
    used_kv: int
    used_tile: int
    pending_free: int
    free_pages: int
    low_frontier: int
    high_frontier: int


class UnifiedArena:
    """Two-ended virtual-to-physical page arena with WAR-safe deferred reclamation."""

    def __init__(self, capacity: int) -> None:
        self._capacity = require_int(capacity, "capacity", minimum=1)
        self._next_vpage = 1
        self._low_frontier = 0
        self._high_used_from_top = 0
        self._v2p: dict[int, tuple[BandKind, int]] = {}
        self._p2v: list[tuple[BandKind, int] | None] = [None] * self._capacity
        self._gdn_holes: list[int] = []  # min-heap of physical indices
        self._kv_holes: list[int] = []  # max-heap via negated physical indices
        self._tile_holes: list[int] = []  # min-heap of reclaimed tile indices
        self._pending: dict[int, list[tuple[BandKind, int, int]]] = {}
        self._used_gdn = 0
        self._used_kv = 0
        self._used_tile = 0
        self._pending_count = 0
        self._retired: list[tuple[int, int]] = []

    @property
    def capacity(self) -> int:
        """Total number of uniform physical pages managed by this arena."""
        return self._capacity

    def _high_boundary(self) -> int:
        return self._capacity - self._high_used_from_top

    def _free_middle_slots(self) -> int:
        lo = self._low_frontier
        hi = self._high_boundary()
        return sum(1 for idx in range(lo, hi) if self._p2v[idx] is None)

    def stats(self) -> ArenaStats:
        """Return a snapshot of current occupancy, frontiers, and pending WAR frees."""
        occupied = self._used_gdn + self._used_kv + self._used_tile + self._pending_count
        return ArenaStats(
            capacity=self._capacity,
            used_gdn=self._used_gdn,
            used_kv=self._used_kv,
            used_tile=self._used_tile,
            pending_free=self._pending_count,
            free_pages=max(0, self._capacity - occupied),
            low_frontier=self._low_frontier,
            high_frontier=self._high_boundary(),
        )

    def resolve(self, vpage: int) -> int | None:
        """Return the current physical page index for live ``vpage``, or ``None``."""
        entry = self._v2p.get(vpage)
        return None if entry is None else entry[1]

    def _valid_holes_count(self, band: BandKind) -> int:
        if band is BandKind.GDN_STATE:
            lo = self._low_frontier
            return sum(1 for p in set(self._gdn_holes) if p < lo and self._p2v[p] is None)
        if band is BandKind.KV:
            hi = self._high_boundary()
            return sum(1 for np in set(self._kv_holes) if -np >= hi and self._p2v[-np] is None)
        lo = self._low_frontier
        hi = self._high_boundary()
        return sum(1 for p in set(self._tile_holes) if lo <= p < hi and self._p2v[p] is None)

    def acquire(self, band: BandKind, count: int) -> tuple[int, ...]:
        """Acquire ``count`` virtual pages in ``band``, failing fast without partial mutation."""
        n = require_int(count, "count", minimum=0)
        if not isinstance(cast("object", band), BandKind):
            raise TypeError("unknown page band")
        if n == 0:
            return ()
        middle = self._free_middle_slots()
        avail = middle if band is BandKind.TILE else self._valid_holes_count(band) + middle
        if avail < n:
            raise CapacityError(
                f"arena cannot acquire {n} page(s) for {band.value}: only {avail} available",
                context={"band": band.value, "requested": n, "available": avail},
            )
        out: list[int] = []
        for _ in range(n):
            if band is BandKind.GDN_STATE:
                phys = self._pop_gdn_phys()
                self._used_gdn += 1
            elif band is BandKind.KV:
                phys = self._pop_kv_phys()
                self._used_kv += 1
            else:
                phys = self._pop_tile_phys()
                self._used_tile += 1
            vpage = self._next_vpage
            self._next_vpage += 1
            self._v2p[vpage] = (band, phys)
            self._p2v[phys] = (band, vpage)
            out.append(vpage)
        return tuple(out)

    def _pop_gdn_phys(self) -> int:
        while self._gdn_holes:
            p = heapq.heappop(self._gdn_holes)
            if p < self._low_frontier and self._p2v[p] is None:
                return p
        hi = self._high_boundary()
        if self._low_frontier < hi:
            if self._p2v[self._low_frontier] is None:
                p = self._low_frontier
                self._low_frontier += 1
                return p
            for idx in range(self._low_frontier, hi):
                if self._p2v[idx] is None:
                    return idx
        raise CapacityError("no physical page available for gdn_state")

    def _pop_kv_phys(self) -> int:
        while self._kv_holes:
            p = -heapq.heappop(self._kv_holes)
            if p >= self._high_boundary() and self._p2v[p] is None:
                return p
        if self._high_boundary() > self._low_frontier:
            p = self._high_boundary() - 1
            if self._p2v[p] is None:
                self._high_used_from_top += 1
                return p
            for idx in range(p, self._low_frontier - 1, -1):
                if self._p2v[idx] is None:
                    return idx
        raise CapacityError("no physical page available for kv")

    def _pop_tile_phys(self) -> int:
        lo = self._low_frontier
        hi = self._high_boundary()
        while self._tile_holes:
            p = heapq.heappop(self._tile_holes)
            if lo <= p < hi and self._p2v[p] is None:
                return p
        if lo < hi:
            mid = lo + (hi - lo) // 2
            for delta in range(hi - lo + 1):
                if mid + delta < hi and self._p2v[mid + delta] is None:
                    return mid + delta
                if delta > 0 and mid - delta >= lo and self._p2v[mid - delta] is None:
                    return mid - delta
        raise CapacityError("no physical page available for tile")

    def free(
        self,
        band: BandKind,
        vpages: Sequence[int],
        *,
        fwd_id: int | None = None,
        step_id: int | None = None,
    ) -> None:
        """Logically free ``vpages`` immediately; defer physical reuse until ``fwd_id`` retires."""
        if step_id is not None:
            if fwd_id is not None:
                raise ValueError("supply only one step identifier")
            fwd_id = step_id
        if fwd_id is not None:
            require_int(fwd_id, "step_id", minimum=0)
            if any(lo <= fwd_id <= hi for lo, hi in self._retired):
                raise ValueError("cannot defer release to an already processed step")
        if not isinstance(cast("object", band), BandKind):
            raise TypeError("unknown page band")
        vpages = tuple(vpages)
        if len(set(vpages)) != len(vpages):
            raise ValueError("duplicate page in release")
        for vp in vpages:
            require_int(vp, "page", minimum=1)
            entry = self._v2p.get(vp)
            if entry is None:
                raise ValueError(f"vpage {vp} is not owned by the arena")
            if entry[0] is not band:
                raise ValueError(
                    f"vpage {vp} is owned by {entry[0].value}, cannot free from {band.value}"
                )

        for vp in vpages:
            _, phys = self._v2p.pop(vp)
            if band is BandKind.GDN_STATE:
                self._used_gdn -= 1
            elif band is BandKind.KV:
                self._used_kv -= 1
            else:
                self._used_tile -= 1
            if fwd_id is not None:
                self._pending.setdefault(fwd_id, []).append((band, vp, phys))
                self._pending_count += 1
            else:
                self._reclaim_physical(band, phys)

    def on_step_processed(self, fwd_id: int) -> int:
        """Retire all physical pages deferred on ``fwd_id`` and return the count reclaimed."""
        require_int(fwd_id, "fwd_id", minimum=0)
        start = end = fwd_id
        ranges: list[tuple[int, int]] = []
        for lo, hi in self._retired:
            if hi + 1 < start or lo > end + 1:
                ranges.append((lo, hi))
            else:
                start, end = min(start, lo), max(end, hi)
        ranges.append((start, end))
        self._retired = ranges
        entries = self._pending.pop(fwd_id, None)
        if not entries:
            return 0
        self._pending_count -= len(entries)
        for band, _vp, phys in entries:
            self._reclaim_physical(band, phys)
        return len(entries)

    def _reclaim_physical(self, band: BandKind, phys: int) -> None:
        self._p2v[phys] = None
        if band is BandKind.GDN_STATE:
            if phys < self._low_frontier:
                heapq.heappush(self._gdn_holes, phys)
            self._shrink_low_frontier()
        elif band is BandKind.KV:
            if phys >= self._high_boundary():
                heapq.heappush(self._kv_holes, -phys)
            self._shrink_high_frontier()
        else:
            heapq.heappush(self._tile_holes, phys)

    def _shrink_low_frontier(self) -> None:
        while self._low_frontier > 0 and self._p2v[self._low_frontier - 1] is None:
            self._low_frontier -= 1

    def _shrink_high_frontier(self) -> None:
        while self._high_used_from_top > 0 and self._p2v[self._high_boundary()] is None:
            self._high_used_from_top -= 1

    def flush_opportunistic(self, band: BandKind, *, max_moves: int = 4096) -> tuple[MoveOp, ...]:
        """Bounded lazy compaction for ``GDN_STATE`` or ``KV`` (skips ``TILE`` & unretired WAR)."""
        if band is BandKind.TILE or max_moves <= 0 or self._pending_count > 0:
            return ()
        moves: list[MoveOp] = []
        if band is BandKind.GDN_STATE:
            while len(moves) < max_moves:
                self._shrink_low_frontier()
                hole = self._pop_valid_gdn_hole()
                if hole is None or self._low_frontier == 0:
                    break
                tail = self._low_frontier - 1
                if hole >= tail:
                    break
                entry = self._p2v[tail]
                if entry is None or entry[0] is not BandKind.GDN_STATE:
                    break
                vp = entry[1]
                self._p2v[tail] = None
                self._p2v[hole] = (BandKind.GDN_STATE, vp)
                self._v2p[vp] = (BandKind.GDN_STATE, hole)
                self._low_frontier -= 1
                moves.append(MoveOp(vpage=vp, src_phys=tail, dst_phys=hole))
            self._shrink_low_frontier()
        elif band is BandKind.KV:
            while len(moves) < max_moves:
                self._shrink_high_frontier()
                hole = self._pop_valid_kv_hole()
                if hole is None or self._high_used_from_top == 0:
                    break
                tail = self._high_boundary()
                if hole <= tail:
                    break
                entry = self._p2v[tail]
                if entry is None or entry[0] is not BandKind.KV:
                    break
                vp = entry[1]
                self._p2v[tail] = None
                self._p2v[hole] = (BandKind.KV, vp)
                self._v2p[vp] = (BandKind.KV, hole)
                self._high_used_from_top -= 1
                moves.append(MoveOp(vpage=vp, src_phys=tail, dst_phys=hole))
            self._shrink_high_frontier()
        return tuple(moves)

    def _pop_valid_gdn_hole(self) -> int | None:
        while self._gdn_holes:
            p = heapq.heappop(self._gdn_holes)
            if p < self._low_frontier and self._p2v[p] is None:
                return p
        return None

    def _pop_valid_kv_hole(self) -> int | None:
        while self._kv_holes:
            p = -heapq.heappop(self._kv_holes)
            if p >= self._high_boundary() and self._p2v[p] is None:
                return p
        return None

    def check_integrity(self) -> None:
        """Verify all bidirectional v2p/p2v, frontier, counter, and pending invariants."""
        if self._low_frontier > self._high_boundary():
            raise EngineError(
                f"arena frontiers crossed: low={self._low_frontier} > high={self._high_boundary()}"
            )
        counts = {BandKind.GDN_STATE: 0, BandKind.KV: 0, BandKind.TILE: 0}
        for vp, (band, phys) in self._v2p.items():
            if phys < 0 or phys >= self._capacity:
                raise EngineError(f"vpage {vp} mapped out of range: {phys}")
            if self._p2v[phys] != (band, vp):
                raise EngineError(f"v2p/p2v mismatch for vpage {vp} -> phys {phys}")
            counts[band] += 1
        if (
            counts[BandKind.GDN_STATE] != self._used_gdn
            or counts[BandKind.KV] != self._used_kv
            or counts[BandKind.TILE] != self._used_tile
        ):
            raise EngineError("arena band counters disagree with v2p table")
        for entries in self._pending.values():
            for band, page, phys in entries:
                if self._p2v[phys] != (band, page) or page in self._v2p:
                    raise EngineError("pending page ownership is inconsistent")
        pending_total = sum(len(v) for v in self._pending.values())
        if pending_total != self._pending_count:
            raise EngineError("arena pending_count disagrees with pending map")
        p2v_occupied = sum(1 for slot in self._p2v if slot is not None)
        if p2v_occupied != len(self._v2p) + self._pending_count:
            raise EngineError(
                f"arena p2v occupied {p2v_occupied} != live {len(self._v2p)} "
                f"+ pending {self._pending_count}"
            )
