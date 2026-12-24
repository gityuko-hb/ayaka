"""Recurrent state slot allocation and adaptive block-aligned state checkpointing.

Pure Python bookkeeping with no torch dependency: manages fixed per-request
recurrent state slots alongside paged KV blocks and a bounded priority/LRU
host checkpoint store keyed by block-chain digests for exact linear-attention
prefix-cache hits (with optional write-through SSD persistence).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ayaka.core.errors import EngineError
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from ayaka.configs.cache import StateCheckpointPolicy
    from ayaka.core.types import RequestId
    from ayaka.kvcache.disk_prefix import DiskPrefix

__all__ = [
    "PADDING_STATE_SLOT",
    "StateCheckpointStats",
    "StateCheckpointStore",
    "StateSlotPool",
]

#: Slot 0 is always reserved for padding requests, just like KV block 0.
PADDING_STATE_SLOT = 0


@dataclass(slots=True)
class _CheckpointEntry:
    payload: object
    nbytes: int
    priority: int = 0
    hits: int = 0
    pinned: bool = False


@dataclass(frozen=True, slots=True)
class StateCheckpointStats:
    """Cumulative telemetry for recurrent state checkpointing and prefix reuse."""

    policy: StateCheckpointPolicy
    stride_blocks: int
    max_bytes: int
    current_bytes: int
    checkpoints_retained: int
    checkpoints_created: int
    bytes_copied: int
    evictions: int
    hits: int
    misses: int
    restored_tokens: int
    checkpoint_ms_total: float
    pinned_count: int
    disk_writes: int
    disk_restores: int


class StateSlotPool:
    """Fixed-capacity allocator mapping live requests to recurrent state slots.

    Slots ``1 .. max_slots - 1`` can be assigned to requests; slot ``0`` is
    permanently reserved as the padding slot and is never assigned.

    Args:
        max_slots: Total slots in the backing pool, including padding slot 0;
            must be at least 2.
    """

    def __init__(self, max_slots: int) -> None:
        require_int(max_slots, "max_slots", minimum=2)
        self._max_slots = max_slots
        # Popped from the end so slots are handed out 1, 2, ...
        self._free: list[int] = list(range(max_slots - 1, 0, -1))
        self._slots: dict[RequestId, int] = {}

    @property
    def max_slots(self) -> int:
        """Total slots tracked, including padding slot 0."""
        return self._max_slots

    @property
    def usable_slots(self) -> int:
        """Slots assignable to requests (``max_slots - 1``)."""
        return self._max_slots - 1

    @property
    def free_count(self) -> int:
        """Slots currently free."""
        return len(self._free)

    @property
    def used_count(self) -> int:
        """Slots currently assigned to requests."""
        return len(self._slots)

    def has(self, request_id: RequestId) -> bool:
        """Whether ``request_id`` holds a state slot."""
        return request_id in self._slots

    def slot_of(self, request_id: RequestId) -> int:
        """Return the state slot assigned to ``request_id``."""
        return self._slots[request_id]

    def allocate(self, request_id: RequestId) -> int | None:
        """Assign a free slot to ``request_id``, or return existing slot if already assigned.

        Returns ``None`` if no slot is free without mutating state.
        """
        existing = self._slots.get(request_id)
        if existing is not None:
            return existing
        if not self._free:
            return None
        slot = self._free.pop()
        self._slots[request_id] = slot
        return slot

    def release(self, request_id: RequestId) -> int | None:
        """Release ``request_id``'s slot back to the pool; returns the released slot or ``None``."""
        slot = self._slots.pop(request_id, None)
        if slot is None:
            return None
        self._free.append(slot)
        return slot

    def check_integrity(self) -> None:
        """Verify no slot is leaked, duplicated, or out of range."""
        problems: list[str] = []
        used = list(self._slots.values())
        free = self._free
        if len(set(used)) != len(used):
            problems.append("two requests hold the same state slot")
        if len(set(free)) != len(free):
            problems.append("free state slot appears twice")
        overlap = set(used) & set(free)
        if overlap:
            problems.append(f"state slots {sorted(overlap)} are both used and free")
        all_slots = set(used) | set(free)
        expected = set(range(1, self._max_slots))
        if all_slots != expected:
            problems.append(
                f"state slots account for {len(all_slots)} slots instead of {len(expected)}"
            )
        if problems:
            raise EngineError("state slot pool is inconsistent: " + "; ".join(problems))


class StateCheckpointStore:
    """Bounded priority/LRU store of recurrent state checkpoints indexed by block-chain digest.

    Supports two placement policies:
    - ``"fixed"``: checkpoints every ``stride_blocks`` blocks plus prompt-tail boundaries.
    - ``"adaptive"``: dense near early system-prompt anchors and active conversation tails,
      progressively sparser through distant immutable history, and capped against
      ``max_bytes // slot_bytes`` so long 128K-1M prefills never copy snapshots that would
      immediately be evicted before the prompt finishes.

    Retention protects pinned and frequently reused checkpoints ahead of transient history.
    """

    def __init__(
        self,
        max_bytes: int,
        stride_blocks: int = 1,
        *,
        policy: StateCheckpointPolicy = "fixed",
        slot_bytes: int = 0,
    ) -> None:
        require_int(max_bytes, "max_bytes", minimum=0)
        require_int(stride_blocks, "stride_blocks", minimum=1)
        require_int(slot_bytes, "slot_bytes", minimum=0)
        if policy not in ("fixed", "adaptive"):
            raise ValueError(f"policy must be 'fixed' or 'adaptive', got {policy!r}")
        self._max_bytes = max_bytes
        self._stride_blocks = stride_blocks
        self._policy: StateCheckpointPolicy = policy
        self._slot_bytes = slot_bytes
        self._interior_key: tuple[int, int] | None = None
        self._interior: frozenset[int] = frozenset()
        self._entries: OrderedDict[bytes, _CheckpointEntry] = OrderedDict()
        self._current_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._checkpoints_created = 0
        self._bytes_copied = 0
        self._restored_tokens = 0
        self._checkpoint_ms_total = 0.0
        self._disk: DiskPrefix | None = None
        self._disk_encoder: Callable[[object], bytes] | None = None
        self._disk_decoder: Callable[[bytes], object | None] | None = None
        self._disk_writes = 0
        self._disk_restores = 0

    @property
    def policy(self) -> StateCheckpointPolicy:
        """Active placement policy (``"fixed"`` or ``"adaptive"``)."""
        return self._policy

    @property
    def max_bytes(self) -> int:
        """Configured byte ceiling."""
        return self._max_bytes

    @property
    def stride_blocks(self) -> int:
        """Base block interval between state checkpoints."""
        return self._stride_blocks

    @property
    def slot_bytes(self) -> int:
        """Expected bytes per complete recurrent state checkpoint (0 if unspecified)."""
        return self._slot_bytes

    @property
    def current_bytes(self) -> int:
        """Total bytes currently held in the checkpoint store."""
        return self._current_bytes

    @property
    def count(self) -> int:
        """Number of checkpoints currently stored."""
        return len(self._entries)

    @property
    def hits(self) -> int:
        """Successful checkpoint lookups."""
        return self._hits

    @property
    def misses(self) -> int:
        """Missed checkpoint lookups."""
        return self._misses

    @property
    def evictions(self) -> int:
        """Checkpoints evicted to stay within ``max_bytes``."""
        return self._evictions

    def attach_disk(
        self,
        disk: DiskPrefix,
        *,
        encoder: Callable[[object], bytes],
        decoder: Callable[[bytes], object | None],
    ) -> None:
        """Attach an L3 :class:`DiskPrefix` store for persistent GDN state checkpoints."""
        self._disk = disk
        self._disk_encoder = encoder
        self._disk_decoder = decoder

    def detach_disk(self) -> None:
        """Detach any L3 disk store."""
        self._disk = None
        self._disk_encoder = None
        self._disk_decoder = None

    def _adaptive_stride(self, block_index: int) -> int:
        """Stride by depth alone, for a prompt whose length or state size is unknown."""
        base = self._stride_blocks
        pos1 = block_index + 1
        if pos1 < 4 * base:
            return base
        if pos1 < 16 * base:
            return base * 4
        if pos1 < 64 * base:
            return base * 16
        return base * 64

    def _adaptive_interior(self, prompt_blocks: int, capacity: int) -> frozenset[int]:
        """Blocks to checkpoint between the early anchor and the tail of a prompt.

        A later turn mostly edits a prompt near its end, and everything after the last checkpoint
        before the edit is computed again. So the distances to the tail grow geometrically: with
        ratio ``r`` a request recomputes at most about ``r`` times what its edit requires, wherever
        the edit is. The ratio is the smallest that spans the prompt with the slots the budget has.
        """
        key = (prompt_blocks, capacity)
        if self._interior_key == key:
            return self._interior
        base = self._stride_blocks
        tail = prompt_blocks - 2
        slots = capacity - 2
        chosen: set[int] = set()
        span = tail - base  # from the early anchor (block ``base - 1``) to the tail
        if slots > 0 and span > base:
            ratio = max(1.0, (span / base) ** (1.0 / slots))
            distance = float(base)
            last = 0
            for _ in range(slots):
                step = max(last + base, round(distance))
                if step >= span:
                    break
                chosen.add(tail - step)
                last = step
                distance *= ratio
        self._interior_key, self._interior = key, frozenset(chosen)
        return self._interior

    def should_checkpoint(
        self,
        block_index: int,
        *,
        prompt_blocks: int | None = None,
        boundary_blocks: Collection[int] = (),
    ) -> bool:
        """Whether 0-based ``block_index`` lands on a checkpoint boundary."""
        if self._max_bytes == 0:
            return False
        if self._slot_bytes > 0 and self._slot_bytes > self._max_bytes:
            return False
        if block_index in boundary_blocks:
            return True
        pos1 = block_index + 1
        if self._policy == "fixed":
            return pos1 % self._stride_blocks == 0
        base = self._stride_blocks
        if self._slot_bytes > 0:
            capacity = self._max_bytes // self._slot_bytes
            if capacity <= 1:
                return False
            if pos1 == base and (prompt_blocks is None or prompt_blocks > base + 2):
                return True
            if capacity == 2:
                return False
            if prompt_blocks is not None:
                return block_index in self._adaptive_interior(prompt_blocks, capacity)
        elif pos1 == base:
            return True
        return pos1 % self._adaptive_stride(block_index) == 0

    def plan_prompt_checkpoints(
        self, prompt_blocks: int, *, include_tail: bool = True
    ) -> tuple[int, ...]:
        """Return 0-based block indices that will be checkpointed for a prompt."""
        require_int(prompt_blocks, "prompt_blocks", minimum=0)
        if prompt_blocks == 0 or self._max_bytes == 0:
            return ()
        if self._slot_bytes > 0 and self._slot_bytes > self._max_bytes:
            return ()
        tail = prompt_blocks - 2 if include_tail and prompt_blocks >= 2 else -1
        return tuple(
            idx
            for idx in range(prompt_blocks)
            if idx == tail or self.should_checkpoint(idx, prompt_blocks=prompt_blocks)
        )

    def contains(self, digest: bytes) -> bool:
        """Read-only check whether ``digest`` is resident in host RAM."""
        return digest in self._entries

    def has_anywhere(self, digest: bytes) -> bool:
        """Whether ``digest`` is available in host RAM or persisted on attached disk."""
        if digest in self._entries:
            return True
        return self._disk is not None and self._disk.has_state(digest)

    def promote_from_disk(self, digest: bytes) -> bool:
        """Load a persisted state checkpoint from disk into host RAM if absent."""
        if digest in self._entries:
            return True
        if self._disk is None or self._disk_decoder is None:
            return False
        raw = self._disk.read_state(digest)
        if raw is None:
            return False
        payload = self._disk_decoder(raw)
        if payload is None:
            return False
        if not self.put(digest, payload, len(raw), priority=1, persist=False):
            return False
        self._disk_restores += 1
        return True

    def get(self, digest: bytes) -> object | None:
        """Retrieve checkpoint payload for ``digest`` and promote it in LRU order."""
        entry = self._entries.get(digest)
        if entry is None:
            self._misses += 1
            return None
        entry.hits += 1
        self._entries.move_to_end(digest)
        self._hits += 1
        return entry.payload

    def pin(self, digest: bytes) -> bool:
        """Pin a resident checkpoint against eviction (e.g. shared system prompt)."""
        entry = self._entries.get(digest)
        if entry is None:
            return False
        entry.pinned = True
        self._entries.move_to_end(digest)
        return True

    def unpin(self, digest: bytes) -> bool:
        """Unpin a resident checkpoint."""
        entry = self._entries.get(digest)
        if entry is None:
            return False
        entry.pinned = False
        return True

    def record_restored_tokens(self, tokens: int) -> None:
        """Account for prompt tokens skipped via a recurrent state checkpoint restore."""
        if tokens > 0:
            self._restored_tokens += int(tokens)

    def record_checkpoint_ms(self, elapsed_ms: float) -> None:
        """Account for wall-clock milliseconds spent creating recurrent checkpoints."""
        if elapsed_ms > 0.0:
            self._checkpoint_ms_total += float(elapsed_ms)

    def _eviction_victim(self) -> bytes | None:
        """Choose the oldest unpinned entry in the lowest retention tier."""
        victim: bytes | None = None
        best_rank: tuple[int, int] | None = None
        for key, entry in self._entries.items():
            if entry.pinned:
                continue
            rank = (entry.priority, 1 if entry.hits > 0 else 0)
            if best_rank is None or rank < best_rank:
                best_rank = rank
                victim = key
                if rank == (0, 0):
                    break
        return victim

    def put(
        self,
        digest: bytes,
        payload: object,
        nbytes: int,
        *,
        priority: int = 0,
        persist: bool = True,
    ) -> bool:
        """Insert or update a checkpoint payload under ``digest``.

        Evicts lowest-priority unpinned oldest entries until ``nbytes`` fits within
        ``max_bytes``. Returns ``False`` without storing if ``nbytes > max_bytes`` or
        if pinned entries leave insufficient room.
        """
        require_int(nbytes, "nbytes", minimum=0)
        if nbytes > self._max_bytes:
            return False
        existing = self._entries.get(digest)
        existing_bytes = existing.nbytes if existing is not None else 0
        pinned_bytes = sum(e.nbytes for k, e in self._entries.items() if e.pinned and k != digest)
        if pinned_bytes + nbytes > self._max_bytes:
            return False
        if existing is not None:
            self._entries.pop(digest)
            self._current_bytes -= existing_bytes
        while self._entries and self._current_bytes + nbytes > self._max_bytes:
            victim = self._eviction_victim()
            if victim is None:
                return False
            evicted = self._entries.pop(victim)
            self._current_bytes -= evicted.nbytes
            self._evictions += 1
        preserved_hits = existing.hits if existing is not None else 0
        preserved_pin = existing.pinned if existing is not None else False
        preserved_prio = max(priority, existing.priority) if existing is not None else priority
        self._entries[digest] = _CheckpointEntry(
            payload=payload,
            nbytes=nbytes,
            priority=preserved_prio,
            hits=preserved_hits,
            pinned=preserved_pin,
        )
        self._current_bytes += nbytes
        self._checkpoints_created += 1
        self._bytes_copied += nbytes
        if persist and self._disk is not None and self._disk_encoder is not None:
            encoded = self._disk_encoder(payload)
            if self._disk.write_state(digest, encoded):
                self._disk_writes += 1
        return True

    def stats(self) -> StateCheckpointStats:
        """Return cumulative telemetry for this checkpoint store."""
        return StateCheckpointStats(
            policy=self._policy,
            stride_blocks=self._stride_blocks,
            max_bytes=self._max_bytes,
            current_bytes=self._current_bytes,
            checkpoints_retained=len(self._entries),
            checkpoints_created=self._checkpoints_created,
            bytes_copied=self._bytes_copied,
            evictions=self._evictions,
            hits=self._hits,
            misses=self._misses,
            restored_tokens=self._restored_tokens,
            checkpoint_ms_total=self._checkpoint_ms_total,
            pinned_count=sum(1 for e in self._entries.values() if e.pinned),
            disk_writes=self._disk_writes,
            disk_restores=self._disk_restores,
        )

    def clear(self) -> None:
        """Drop all stored checkpoints."""
        self._entries.clear()
        self._current_bytes = 0

    def check_integrity(self) -> None:
        """Verify accounting invariants of the checkpoint store."""
        total = sum(entry.nbytes for entry in self._entries.values())
        if total != self._current_bytes:
            raise EngineError(
                f"state checkpoint store bytes mismatch: tracked {self._current_bytes}, "
                f"actual {total}"
            )
        if self._current_bytes > self._max_bytes:
            raise EngineError(
                f"state checkpoint store exceeds max_bytes: "
                f"{self._current_bytes} > {self._max_bytes}"
            )
