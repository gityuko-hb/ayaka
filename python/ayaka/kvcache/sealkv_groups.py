"""Versioned, WAR-safe lifecycle directory for 128-token SealKV Tiered cold groups.

Tracks every cold group (8 SealKV blocks = 128 tokens) of active requests across
``WRITING -> SEALING -> COLD_HOST <-> STAGING -> RETIRING -> FREE``:

- **Atomic publish:** a group becomes visible to decode readers only after both its
  host-RAM sealed records and its GPU index entry are populated and ``commit_publish`` runs.
- **Anti-ABA versioning:** every slot allocation increments a monotonic 64-bit ``version``;
  readers verify ``(slot, version)`` before gathering from host RAM.
- **WAR-safe deferred reclamation:** releasing a request never overwrites slots still
  referenced by in-flight CUDA copy/compute events or an unretired ``fwd_id`` step.
- **Prefix sharing:** immutable cold groups matching ``prefix_digest`` share one physical
  ``(host_slot, index_slot)`` pair via reference counting.

Importing this module does not import torch.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from ayaka.core.errors import CapacityError, EngineError
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "GroupDirectory",
    "GroupDirectoryStats",
    "GroupEntry",
    "GroupState",
]


class GroupState(StrEnum):
    """Lifecycle state of one 128-token SealKV Tiered cold group slot."""

    WRITING = "writing"
    SEALING = "sealing"
    COLD_HOST = "cold_host"
    STAGING = "staging"
    RETIRING = "retiring"
    FREE = "free"


def _empty_owners() -> set[tuple[str, int]]:
    return set()


def _empty_events() -> list[Any]:
    return []


@dataclass(slots=True)
class GroupEntry:
    """Metadata for one physical cold-group slot (shared across all layers and KV heads)."""

    slot: int
    version: int
    token_start: int
    token_count: int
    dca_chunk_id: int
    state: GroupState
    prefix_digest: bytes | None = None
    owners: set[tuple[str, int]] = field(default_factory=_empty_owners)
    read_pins: int = 0
    retire_fwd_id: int | None = None
    pending_events: list[Any] = field(default_factory=_empty_events)

    @property
    def ref_count(self) -> int:
        """Total active owners plus active in-flight read pins."""
        return len(self.owners) + self.read_pins


@dataclass(frozen=True, slots=True)
class GroupDirectoryStats:
    """Occupancy and lifecycle counters for :class:`GroupDirectory`."""

    capacity_slots: int
    live_slots: int
    sealing_slots: int
    retiring_slots: int
    free_slots: int
    live_requests: int
    shared_prefix_slots: int
    total_published: int
    total_retired: int
    prefix_hits: int


def _events_complete(events: list[Any]) -> bool:
    """Return True when every attached CUDA-like event has completed (or none exist)."""
    remaining: list[Any] = []
    for ev in events:
        if ev is None:
            continue
        query = getattr(ev, "query", None)
        if callable(query) and not bool(query()):
            remaining.append(ev)
        # Non-queryable sentinel objects are treated as already complete.
    events[:] = remaining
    return not events


class GroupDirectory:
    """Versioned slot allocator and residency table for SealKV Tiered cold groups.

    Slot ``0`` is reserved as the padding sentinel (matching ``BlockPool``); usable
    physical group slots are ``1 .. capacity_slots - 1``.
    """

    def __init__(self, capacity_slots: int) -> None:
        cap = require_int(capacity_slots, "capacity_slots", minimum=2)
        self._capacity = cap
        self._free: deque[int] = deque(range(1, cap))
        self._slots: dict[int, GroupEntry] = {}
        self._retiring: dict[int, GroupEntry] = {}
        self._requests: dict[str, dict[int, int]] = {}  # req_id -> {group_idx: slot}
        self._prefix_index: dict[bytes, int] = {}  # digest -> slot
        self._retired_fwd_ids: set[int] = set()
        self._next_version = 1
        self._total_published = 0
        self._total_retired = 0
        self._prefix_hits = 0

    @property
    def capacity_slots(self) -> int:
        """Total slot count including padding slot 0."""
        return self._capacity

    @property
    def usable_slots(self) -> int:
        """Usable physical group slots (``capacity_slots - 1``)."""
        return self._capacity - 1

    @property
    def free_count(self) -> int:
        """Immediately available physical slots after reaping completed retirements."""
        self.reap_retired()
        return len(self._free)

    def _alloc_version(self) -> int:
        ver = self._next_version
        self._next_version += 1
        return ver

    def begin_seal(
        self,
        request_id: str,
        group_idx: int,
        *,
        token_start: int,
        token_count: int,
        dca_chunk_id: int = 0,
        prefix_digest: bytes | None = None,
    ) -> tuple[GroupEntry, bool]:
        """Begin sealing ``(request_id, group_idx)`` or attach to an identical live prefix group.

        Returns:
            ``(entry, reused)`` where ``reused=True`` means the group is already published in
            ``COLD_HOST`` and the caller may skip D2H copy and index building.
        """
        require_int(group_idx, "group_idx", minimum=0)
        require_int(token_start, "token_start", minimum=0)
        require_int(token_count, "token_count", minimum=1)
        require_int(dca_chunk_id, "dca_chunk_id", minimum=0)

        req_map = self._requests.get(request_id)
        if req_map is not None and group_idx in req_map:
            raise ValueError(f"group ({request_id!r}, {group_idx}) already tracked")

        self.reap_retired()

        # Prefix deduplication: reuse an already-published identical cold group!
        if prefix_digest is not None:
            existing_slot = self._prefix_index.get(prefix_digest)
            if existing_slot is not None:
                entry = self._slots.get(existing_slot)
                if (
                    entry is not None
                    and entry.state in (GroupState.COLD_HOST, GroupState.STAGING)
                    and entry.token_count == token_count
                    and entry.dca_chunk_id == dca_chunk_id
                ):
                    entry.owners.add((request_id, group_idx))
                    self._requests.setdefault(request_id, {})[group_idx] = existing_slot
                    self._prefix_hits += 1
                    return entry, True

        if not self._free:
            raise CapacityError(
                f"no free SealKV Tiered cold group slot (usable={self.usable_slots}, "
                f"retiring={len(self._retiring)})",
                context={"usable_slots": self.usable_slots, "retiring": len(self._retiring)},
            )
        slot = self._free.popleft()
        entry = GroupEntry(
            slot=slot,
            version=self._alloc_version(),
            token_start=token_start,
            token_count=token_count,
            dca_chunk_id=dca_chunk_id,
            state=GroupState.SEALING,
            prefix_digest=prefix_digest,
            owners={(request_id, group_idx)},
        )
        self._slots[slot] = entry
        return entry, False

    def commit_publish(
        self,
        request_id: str,
        group_idx: int,
        entry: GroupEntry,
        *,
        event: Any = None,
    ) -> None:
        """Atomically publish a ``SEALING`` group into ``COLD_HOST`` after D2H + index build."""
        stored = self._slots.get(entry.slot)
        if stored is not entry or entry.state is not GroupState.SEALING:
            raise EngineError(f"cannot publish slot {entry.slot} from state {entry.state}")
        if (request_id, group_idx) not in entry.owners:
            raise EngineError(f"slot {entry.slot} is not owned by ({request_id!r}, {group_idx})")
        if event is not None:
            entry.pending_events.append(event)
        entry.state = GroupState.COLD_HOST
        self._requests.setdefault(request_id, {})[group_idx] = entry.slot
        if entry.prefix_digest is not None and entry.prefix_digest not in self._prefix_index:
            self._prefix_index[entry.prefix_digest] = entry.slot
        self._total_published += 1

    def abort_seal(self, entry: GroupEntry) -> None:
        """Roll back an unpublished ``SEALING`` slot on D2H or index build failure."""
        stored = self._slots.get(entry.slot)
        if stored is not entry or entry.state is not GroupState.SEALING:
            raise EngineError(f"cannot abort slot {entry.slot} in state {entry.state}")
        self._slots.pop(entry.slot)
        entry.owners.clear()
        entry.state = GroupState.FREE
        self._free.appendleft(entry.slot)

    def live_groups(self, request_id: str) -> tuple[GroupEntry, ...]:
        """Return published cold groups of ``request_id`` ordered by ascending ``group_idx``."""
        req_map = self._requests.get(request_id)
        if not req_map:
            return ()
        return tuple(self._slots[req_map[idx]] for idx in sorted(req_map))

    def live_slots_and_versions(self, request_id: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return ``(slots, versions)`` for all published cold groups of ``request_id``."""
        entries = self.live_groups(request_id)
        return (
            tuple(e.slot for e in entries),
            tuple(e.version for e in entries),
        )

    def pin_for_read(self, slot: int, expected_version: int) -> GroupEntry:
        """Pin a published slot for staging/attention, verifying anti-ABA version match."""
        entry = self._slots.get(slot)
        if entry is None:
            raise EngineError(f"cold group slot {slot} is not live (retired or free)")
        if entry.version != expected_version:
            raise EngineError(
                f"stale cold group handle for slot {slot}: expected v{expected_version}, "
                f"found v{entry.version}"
            )
        if entry.state not in (GroupState.COLD_HOST, GroupState.STAGING):
            raise EngineError(f"cold group slot {slot} is not readable in state {entry.state}")
        entry.read_pins += 1
        entry.state = GroupState.STAGING
        return entry

    def unpin_after_read(self, slot: int, *, event: Any = None) -> None:
        """Release one read pin on ``slot`` and attach the completion CUDA event."""
        entry = self._slots.get(slot) or self._retiring.get(slot)
        if entry is None or entry.read_pins <= 0:
            raise EngineError(f"unbalanced unpin_after_read on slot {slot}")
        if event is not None:
            entry.pending_events.append(event)
        entry.read_pins -= 1
        if entry.state is GroupState.STAGING and entry.read_pins == 0:
            entry.state = GroupState.COLD_HOST
        self.reap_retired()

    def release_request(
        self,
        request_id: str,
        *,
        fwd_id: int | None = None,
        events: Sequence[Any] = (),
    ) -> int:
        """Detach ``request_id`` from all its cold groups; WAR-retire unreferenced slots."""
        if fwd_id is not None:
            require_int(fwd_id, "fwd_id", minimum=0)
            if fwd_id in self._retired_fwd_ids:
                raise ValueError(f"fwd_id {fwd_id} was already retired")
        req_map = self._requests.pop(request_id, None)
        if not req_map:
            return 0
        retired_slots = 0
        for group_idx, slot in req_map.items():
            entry = self._slots.get(slot)
            if entry is None:
                continue
            entry.owners.discard((request_id, group_idx))
            if events:
                entry.pending_events.extend(ev for ev in events if ev is not None)
            if not entry.owners:
                self._slots.pop(slot)
                if (
                    entry.prefix_digest is not None
                    and self._prefix_index.get(entry.prefix_digest) == slot
                ):
                    self._prefix_index.pop(entry.prefix_digest, None)
                entry.state = GroupState.RETIRING
                entry.retire_fwd_id = fwd_id
                self._retiring[slot] = entry
                retired_slots += 1
        self.reap_retired()
        return retired_slots

    def on_step_processed(self, fwd_id: int) -> int:
        """Mark forward step ``fwd_id`` finished and reclaim all ready WAR-deferred slots."""
        require_int(fwd_id, "fwd_id", minimum=0)
        self._retired_fwd_ids.add(fwd_id)
        return self.reap_retired()

    def reap_retired(self) -> int:
        """Reclaim ``RETIRING`` slots whose read pins, ``fwd_id``, and CUDA events have cleared."""
        reclaimed = 0
        for slot in list(self._retiring):
            entry = self._retiring[slot]
            if entry.read_pins > 0:
                continue
            if entry.retire_fwd_id is not None and entry.retire_fwd_id not in self._retired_fwd_ids:
                continue
            if not _events_complete(entry.pending_events):
                continue
            self._retiring.pop(slot)
            entry.state = GroupState.FREE
            self._free.append(slot)
            self._total_retired += 1
            reclaimed += 1
        return reclaimed

    def stats(self) -> GroupDirectoryStats:
        self.reap_retired()
        sealing = sum(1 for e in self._slots.values() if e.state is GroupState.SEALING)
        live = len(self._slots) - sealing
        shared = sum(1 for e in self._slots.values() if len(e.owners) > 1)
        return GroupDirectoryStats(
            capacity_slots=self._capacity,
            live_slots=live,
            sealing_slots=sealing,
            retiring_slots=len(self._retiring),
            free_slots=len(self._free),
            live_requests=len(self._requests),
            shared_prefix_slots=shared,
            total_published=self._total_published,
            total_retired=self._total_retired,
            prefix_hits=self._prefix_hits,
        )

    def check_integrity(self) -> None:
        """Verify disjoint slot ownership, zero leaks, and consistent request/prefix indices."""
        free_set = set(self._free)
        live_set = set(self._slots)
        retiring_set = set(self._retiring)
        if len(free_set) != len(self._free):
            raise EngineError("duplicate slot in GroupDirectory free queue")
        if (free_set & live_set) or (free_set & retiring_set) or (live_set & retiring_set):
            raise EngineError("overlapping slot sets in GroupDirectory")
        total = len(free_set) + len(live_set) + len(retiring_set)
        if total != self.usable_slots:
            raise EngineError(
                f"GroupDirectory slot leak: accounted {total} != usable {self.usable_slots}"
            )
        if 0 in free_set or 0 in live_set or 0 in retiring_set:
            raise EngineError("padding slot 0 leaked into active/free sets")

        for req_id, mapping in self._requests.items():
            for group_idx, slot in mapping.items():
                entry = self._slots.get(slot)
                if entry is None or (req_id, group_idx) not in entry.owners:
                    raise EngineError(
                        f"request ({req_id!r}, {group_idx}) points to invalid slot {slot}"
                    )
                if entry.state not in (GroupState.COLD_HOST, GroupState.STAGING):
                    raise EngineError(
                        f"published request ({req_id!r}, {group_idx}) in non-readable state "
                        f"{entry.state}"
                    )

        for digest, slot in self._prefix_index.items():
            entry = self._slots.get(slot)
            if entry is None or entry.prefix_digest != digest:
                raise EngineError(f"prefix_index points to invalid slot {slot}")
