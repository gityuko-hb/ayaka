"""Fenced distributed mutual exclusion (``PDMutex``) with Hashed Timing Wheel TTL expiry.

Provides:
- :class:`LockScope`: four cluster coordination scopes matching ``proto/ayaka/v1/cluster.proto``.
- :class:`PDMutex`: protocol for acquiring, renewing, handing off, and releasing fenced leases.
- :class:`InProcessPDMutex`: zero-dependency O(1) Hashed Timing Wheel implementation (optionally
  delegating to compiled ``ayaka_native.NativePdMutex`` when ``prefer_native=True``).
- :class:`GrpcPDMutex`: lazy-gRPC client wrapper honoring local split-brain self-fencing.
- :class:`FencedTransferGuard`: pairs a ``BLOCK_TRANSFER_PIN`` lease with :class:`BlockPool`
  pinning/unpinning and split-brain self-fencing.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

from ayaka.utils.import_utils import require_module
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ayaka.kvcache.blocks import BlockPool

__all__ = [
    "ExpiredLease",
    "FencedTransferGuard",
    "GrpcPDMutex",
    "InProcessPDMutex",
    "LeaseHandle",
    "LeaseReply",
    "LockScope",
    "PDMutex",
]

_WHEEL_SLOTS = 256
_WHEEL_MASK = _WHEEL_SLOTS - 1


class LockScope(StrEnum):
    """Resource lock scopes matching ``proto/ayaka/v1/cluster.proto::LockScope``."""

    REQUEST_HANDOFF = "request_handoff"
    PREFIX_FLIGHT = "prefix_flight"
    BLOCK_TRANSFER_PIN = "block_pin"
    L3_OBJECT_WRITE = "l3_write"


type LockKeyTuple = tuple[LockScope, str]


@dataclass(frozen=True, slots=True)
class LeaseHandle:
    """Fenced lease handle held by a worker node."""

    lease_id: int
    key: LockKeyTuple
    owner_id: str
    fence_epoch: int
    expires_at_ms: int

    def local_deadline_ms(self, renew_margin_ms: int) -> int:
        """Local self-fencing cutoff ``max(0, expires_at_ms - renew_margin_ms)``."""
        return max(0, self.expires_at_ms - renew_margin_ms)

    def is_locally_valid(self, now_ms: int, renew_margin_ms: int) -> bool:
        """Whether this worker may still perform fenced I/O without risking split-brain."""
        return now_ms < self.local_deadline_ms(renew_margin_ms)


@dataclass(frozen=True, slots=True)
class LeaseReply:
    """Outcome of an ``acquire``, ``renew``, ``handoff``, or ``release`` call."""

    granted: bool
    lease_id: int
    fence_epoch: int
    expires_at_ms: int
    current_owner: str

    def to_handle(self, key: LockKeyTuple) -> LeaseHandle | None:
        """Convert a granted reply into a :class:`LeaseHandle`, or ``None`` if denied."""
        if not self.granted:
            return None
        return LeaseHandle(
            lease_id=self.lease_id,
            key=key,
            owner_id=self.current_owner,
            fence_epoch=self.fence_epoch,
            expires_at_ms=self.expires_at_ms,
        )


@dataclass(frozen=True, slots=True)
class ExpiredLease:
    """Notification emitted when a lease expires via TTL timeout."""

    lease_id: int
    key: LockKeyTuple
    previous_owner: str
    new_fence_epoch: int


@runtime_checkable
class PDMutex(Protocol):
    """Contract for fenced cluster leases across P/D handoff, prefix flight, pins, and L3."""

    @property
    def active_leases(self) -> int:
        """Number of currently active leases."""
        ...

    def acquire(
        self,
        key: LockKeyTuple,
        owner_id: str,
        ttl_ms: int,
        now_ms: int,
    ) -> LeaseReply:
        """Acquire a lease on ``key`` for ``owner_id``."""
        ...

    def renew(
        self,
        lease_id: int,
        owner_id: str,
        expected_fence: int,
        ttl_ms: int,
        now_ms: int,
    ) -> LeaseReply:
        """Extend an active lease without changing its ``fence_epoch``."""
        ...

    def handoff(
        self,
        lease_id: int,
        from_owner: str,
        to_owner: str,
        expected_fence: int,
        new_ttl_ms: int,
        now_ms: int,
    ) -> LeaseReply:
        """Atomically transfer lease ownership and advance ``fence_epoch``."""
        ...

    def release(
        self,
        lease_id: int,
        owner_id: str,
        expected_fence: int,
        now_ms: int,
    ) -> LeaseReply:
        """Release an active lease and advance ``fence_epoch``."""
        ...

    def verify_fence(
        self,
        key: LockKeyTuple,
        owner_id: str,
        fence_epoch: int,
        now_ms: int,
    ) -> bool:
        """Return ``True`` iff ``(owner_id, fence_epoch)`` holds an unexpired lease on ``key``."""
        ...

    def expire_tick(self, now_ms: int) -> tuple[ExpiredLease, ...]:
        """Advance timing wheel to ``now_ms`` and return all expired leases."""
        ...


class _NativeLeaseReplyProto(Protocol):
    granted: bool
    lease_id: int
    fence_epoch: int
    expires_at_ms: int
    current_owner: str


class _NativeExpiredLeaseProto(Protocol):
    lease_id: int
    scope: str
    resource_key: str
    previous_owner: str
    new_fence_epoch: int


class _NativePdMutexProto(Protocol):
    active_leases: int
    current_fence_epoch: int

    def acquire(
        self, scope: str, resource_key: str, owner_id: str, ttl_ms: int, now_ms: int
    ) -> _NativeLeaseReplyProto: ...
    def renew(
        self, lease_id: int, owner_id: str, expected_fence: int, ttl_ms: int, now_ms: int
    ) -> _NativeLeaseReplyProto: ...
    def handoff(
        self,
        lease_id: int,
        from_owner: str,
        to_owner: str,
        expected_fence: int,
        new_ttl_ms: int,
        now_ms: int,
    ) -> _NativeLeaseReplyProto: ...
    def release(
        self, lease_id: int, owner_id: str, expected_fence: int, now_ms: int
    ) -> _NativeLeaseReplyProto: ...
    def verify_fence(
        self, scope: str, resource_key: str, owner_id: str, fence_epoch: int, now_ms: int
    ) -> bool: ...
    def expire_tick(self, now_ms: int) -> list[_NativeExpiredLeaseProto]: ...


class _AyakaNativeClusterMod(Protocol):
    def NativePdMutex(  # noqa: N802
        self, tick_ms: int = 10, initial_fence_epoch: int = 1
    ) -> _NativePdMutexProto: ...


def _load_native_pd_mutex() -> _AyakaNativeClusterMod | None:
    try:
        mod = importlib.import_module("ayaka_native")
    except ImportError:
        return None
    if not hasattr(mod, "NativePdMutex"):
        return None
    return cast("_AyakaNativeClusterMod", mod)


@dataclass(slots=True)
class _PyLeaseEntry:
    lease_id: int
    owner_id: str
    fence_epoch: int
    expires_at_ms: int


@dataclass(slots=True)
class _WheelItem:
    lease_id: int
    key: LockKeyTuple
    expires_at_ms: int


class InProcessPDMutex:
    """O(1) Hashed Timing Wheel ``PDMutex`` with optional compiled Rust ``NativePdMutex`` core."""

    def __init__(
        self,
        *,
        tick_ms: int = 10,
        initial_fence_epoch: int = 1,
        prefer_native: bool = False,
        on_expire: Callable[[ExpiredLease], None] | None = None,
    ) -> None:
        self._tick_ms = require_int(tick_ms, "tick_ms", minimum=1)
        initial_fence = require_int(initial_fence_epoch, "initial_fence_epoch", minimum=1)
        self._on_expire = on_expire
        native_mod = _load_native_pd_mutex() if prefer_native else None
        self._native: _NativePdMutexProto | None = (
            native_mod.NativePdMutex(self._tick_ms, initial_fence)
            if native_mod is not None
            else None
        )
        self._entries: dict[LockKeyTuple, _PyLeaseEntry] = {}
        self._by_lease_id: dict[int, LockKeyTuple] = {}
        self._next_lease_id = 1
        self._next_fence_epoch = initial_fence
        self._current_tick = 0
        self._buckets: list[list[_WheelItem]] = [[] for _ in range(_WHEEL_SLOTS)]

    @property
    def is_native(self) -> bool:
        """Whether this mutex is backed by compiled Rust ``NativePdMutex``."""
        return self._native is not None

    @property
    def active_leases(self) -> int:
        if self._native is not None:
            return self._native.active_leases
        return len(self._entries)

    @property
    def current_fence_epoch(self) -> int:
        """Highest fence epoch allocated so far."""
        if self._native is not None:
            return self._native.current_fence_epoch
        return self._next_fence_epoch - 1

    def _alloc_fence(self) -> int:
        epoch = self._next_fence_epoch
        self._next_fence_epoch += 1
        return epoch

    def _schedule_wheel(self, lease_id: int, key: LockKeyTuple, expires_at_ms: int) -> None:
        slot = (expires_at_ms // self._tick_ms) & _WHEEL_MASK
        self._buckets[slot].append(_WheelItem(lease_id, key, expires_at_ms))

    def _notify_expired(self, items: Sequence[ExpiredLease]) -> None:
        if self._on_expire is not None:
            for item in items:
                self._on_expire(item)

    def acquire(
        self,
        key: LockKeyTuple,
        owner_id: str,
        ttl_ms: int,
        now_ms: int,
    ) -> LeaseReply:
        if not owner_id or ttl_ms < 1:
            raise ValueError("owner_id must be non-empty and ttl_ms >= 1")
        if self._native is not None:
            r = self._native.acquire(str(key[0]), key[1], owner_id, ttl_ms, now_ms)
            return LeaseReply(
                r.granted, r.lease_id, r.fence_epoch, r.expires_at_ms, r.current_owner
            )
        existing = self._entries.get(key)
        if existing is not None and existing.expires_at_ms <= now_ms:
            del self._entries[key]
            self._by_lease_id.pop(existing.lease_id, None)
            self._alloc_fence()
            existing = None
        if existing is not None:
            return LeaseReply(
                granted=False,
                lease_id=existing.lease_id,
                fence_epoch=existing.fence_epoch,
                expires_at_ms=existing.expires_at_ms,
                current_owner=existing.owner_id,
            )
        lease_id = self._next_lease_id
        self._next_lease_id += 1
        fence = self._alloc_fence()
        expires = now_ms + ttl_ms
        self._entries[key] = _PyLeaseEntry(lease_id, owner_id, fence, expires)
        self._by_lease_id[lease_id] = key
        self._schedule_wheel(lease_id, key, expires)
        return LeaseReply(True, lease_id, fence, expires, owner_id)

    def renew(
        self,
        lease_id: int,
        owner_id: str,
        expected_fence: int,
        ttl_ms: int,
        now_ms: int,
    ) -> LeaseReply:
        if ttl_ms < 1:
            raise ValueError("ttl_ms must be >= 1")
        if self._native is not None:
            r = self._native.renew(lease_id, owner_id, expected_fence, ttl_ms, now_ms)
            return LeaseReply(
                r.granted, r.lease_id, r.fence_epoch, r.expires_at_ms, r.current_owner
            )
        key = self._by_lease_id.get(lease_id)
        entry = self._entries.get(key) if key is not None else None
        if key is None or entry is None:
            return LeaseReply(False, 0, self.current_fence_epoch, 0, "")
        if entry.expires_at_ms <= now_ms:
            del self._entries[key]
            self._by_lease_id.pop(lease_id, None)
            return LeaseReply(False, 0, self._alloc_fence(), 0, "")
        if entry.owner_id != owner_id or entry.fence_epoch != expected_fence:
            return LeaseReply(
                False, entry.lease_id, entry.fence_epoch, entry.expires_at_ms, entry.owner_id
            )
        entry.expires_at_ms = now_ms + ttl_ms
        self._schedule_wheel(lease_id, key, entry.expires_at_ms)
        return LeaseReply(
            True, entry.lease_id, entry.fence_epoch, entry.expires_at_ms, entry.owner_id
        )

    def handoff(
        self,
        lease_id: int,
        from_owner: str,
        to_owner: str,
        expected_fence: int,
        new_ttl_ms: int,
        now_ms: int,
    ) -> LeaseReply:
        if not to_owner or new_ttl_ms < 1:
            raise ValueError("to_owner must be non-empty and new_ttl_ms >= 1")
        if self._native is not None:
            r = self._native.handoff(
                lease_id, from_owner, to_owner, expected_fence, new_ttl_ms, now_ms
            )
            return LeaseReply(
                r.granted, r.lease_id, r.fence_epoch, r.expires_at_ms, r.current_owner
            )
        key = self._by_lease_id.get(lease_id)
        entry = self._entries.get(key) if key is not None else None
        if key is None or entry is None:
            return LeaseReply(False, 0, self.current_fence_epoch, 0, "")
        if entry.expires_at_ms <= now_ms:
            del self._entries[key]
            self._by_lease_id.pop(lease_id, None)
            return LeaseReply(False, 0, self._alloc_fence(), 0, "")
        if entry.owner_id != from_owner or entry.fence_epoch != expected_fence:
            return LeaseReply(
                False, entry.lease_id, entry.fence_epoch, entry.expires_at_ms, entry.owner_id
            )
        new_fence = self._alloc_fence()
        entry.owner_id = to_owner
        entry.fence_epoch = new_fence
        entry.expires_at_ms = now_ms + new_ttl_ms
        self._schedule_wheel(lease_id, key, entry.expires_at_ms)
        return LeaseReply(True, lease_id, new_fence, entry.expires_at_ms, to_owner)

    def release(
        self,
        lease_id: int,
        owner_id: str,
        expected_fence: int,
        now_ms: int,
    ) -> LeaseReply:
        if self._native is not None:
            r = self._native.release(lease_id, owner_id, expected_fence, now_ms)
            return LeaseReply(
                r.granted, r.lease_id, r.fence_epoch, r.expires_at_ms, r.current_owner
            )
        key = self._by_lease_id.get(lease_id)
        entry = self._entries.get(key) if key is not None else None
        if key is None or entry is None:
            return LeaseReply(False, 0, self.current_fence_epoch, 0, "")
        if (
            entry.owner_id != owner_id
            or entry.fence_epoch != expected_fence
            or entry.expires_at_ms <= now_ms
        ):
            return LeaseReply(
                False, entry.lease_id, entry.fence_epoch, entry.expires_at_ms, entry.owner_id
            )
        del self._entries[key]
        self._by_lease_id.pop(lease_id, None)
        return LeaseReply(True, lease_id, self._alloc_fence(), 0, "")

    def verify_fence(
        self,
        key: LockKeyTuple,
        owner_id: str,
        fence_epoch: int,
        now_ms: int,
    ) -> bool:
        if self._native is not None:
            return self._native.verify_fence(str(key[0]), key[1], owner_id, fence_epoch, now_ms)
        entry = self._entries.get(key)
        return (
            entry is not None
            and entry.owner_id == owner_id
            and entry.fence_epoch == fence_epoch
            and entry.expires_at_ms > now_ms
        )

    def expire_tick(self, now_ms: int) -> tuple[ExpiredLease, ...]:
        if self._native is not None:
            raw = self._native.expire_tick(now_ms)
            out = tuple(
                ExpiredLease(
                    lease_id=e.lease_id,
                    key=(LockScope(e.scope), e.resource_key),
                    previous_owner=e.previous_owner,
                    new_fence_epoch=e.new_fence_epoch,
                )
                for e in raw
            )
            self._notify_expired(out)
            return out

        target_tick = now_ms // self._tick_ms
        if target_tick < self._current_tick:
            return ()
        steps = target_tick - self._current_tick
        due: list[_WheelItem] = []
        if steps >= _WHEEL_SLOTS:
            for bucket in self._buckets:
                keep: list[_WheelItem] = []
                for item in bucket:
                    (due if item.expires_at_ms <= now_ms else keep).append(item)
                bucket[:] = keep
        else:
            for step in range(steps + 1):
                slot = (self._current_tick + step) & _WHEEL_MASK
                bucket = self._buckets[slot]
                keep = []
                for item in bucket:
                    (due if item.expires_at_ms <= now_ms else keep).append(item)
                bucket[:] = keep
        self._current_tick = target_tick

        expired: list[ExpiredLease] = []
        for item in due:
            entry = self._entries.get(item.key)
            if (
                entry is not None
                and entry.lease_id == item.lease_id
                and entry.expires_at_ms <= now_ms
            ):
                del self._entries[item.key]
                self._by_lease_id.pop(entry.lease_id, None)
                expired.append(
                    ExpiredLease(
                        lease_id=entry.lease_id,
                        key=item.key,
                        previous_owner=entry.owner_id,
                        new_fence_epoch=self._alloc_fence(),
                    )
                )
        result = tuple(expired)
        self._notify_expired(result)
        return result


class _GrpcModuleProto(Protocol):
    def insecure_channel(self, target: str) -> object: ...


class GrpcPDMutex:
    """Lazy-gRPC ``PDMutex`` client bound to ``proto/ayaka/v1/cluster.proto::PDMutexService``.

    Importing this class never imports ``grpc``; ``grpcio`` is loaded lazily via
    :func:`~ayaka.utils.import_utils.require_module` only when opening a remote channel.
    An injectable ``transport`` callable may be passed in unit tests to simulate network partitions.
    """

    def __init__(
        self,
        target: str,
        *,
        renew_margin_ms: int = 50,
        transport: PDMutex | None = None,
    ) -> None:
        self._target = target
        self._renew_margin_ms = require_int(renew_margin_ms, "renew_margin_ms", minimum=0)
        self._transport = transport
        self._channel: object | None = None

    @property
    def target(self) -> str:
        """Coordinator gRPC address (e.g. ``'127.0.0.1:50051'``)."""
        return self._target

    @property
    def renew_margin_ms(self) -> int:
        """Safety margin before lease expiry when the worker self-fences on network loss."""
        return self._renew_margin_ms

    @property
    def active_leases(self) -> int:
        return self._transport.active_leases if self._transport is not None else 0

    def _require_backend(self) -> PDMutex:
        if self._transport is not None:
            return self._transport
        grpc = cast(
            "_GrpcModuleProto",
            require_module(
                "grpc",
                capability="cluster PDMutex gRPC",
                remedy="uv sync --extra grpc",
            ),
        )
        if self._channel is None:
            self._channel = grpc.insecure_channel(self._target)
        raise RuntimeError(
            f"GrpcPDMutex({self._target!r}) requires generated PDMutexService stubs or an "
            "attached transport"
        )

    def acquire(self, key: LockKeyTuple, owner_id: str, ttl_ms: int, now_ms: int) -> LeaseReply:
        return self._require_backend().acquire(key, owner_id, ttl_ms, now_ms)

    def renew(
        self, lease_id: int, owner_id: str, expected_fence: int, ttl_ms: int, now_ms: int
    ) -> LeaseReply:
        return self._require_backend().renew(lease_id, owner_id, expected_fence, ttl_ms, now_ms)

    def handoff(
        self,
        lease_id: int,
        from_owner: str,
        to_owner: str,
        expected_fence: int,
        new_ttl_ms: int,
        now_ms: int,
    ) -> LeaseReply:
        return self._require_backend().handoff(
            lease_id, from_owner, to_owner, expected_fence, new_ttl_ms, now_ms
        )

    def release(self, lease_id: int, owner_id: str, expected_fence: int, now_ms: int) -> LeaseReply:
        return self._require_backend().release(lease_id, owner_id, expected_fence, now_ms)

    def verify_fence(self, key: LockKeyTuple, owner_id: str, fence_epoch: int, now_ms: int) -> bool:
        return self._require_backend().verify_fence(key, owner_id, fence_epoch, now_ms)

    def expire_tick(self, now_ms: int) -> tuple[ExpiredLease, ...]:
        return self._require_backend().expire_tick(now_ms)


class FencedTransferGuard:
    """Pairs a ``BLOCK_TRANSFER_PIN`` lease with :class:`BlockPool` pinning and self-fencing.

    Pins blocks before remote KV transfer starts, verifies local self-fencing before every chunk
    I/O, and unpins deterministically on release or TTL expiry (crash recovery).
    """

    def __init__(
        self,
        mutex: PDMutex,
        pool: BlockPool,
        *,
        node_id: str,
        group_idx: int,
        renew_margin_ms: int = 50,
    ) -> None:
        self._mutex = mutex
        self._pool = pool
        self._node_id = node_id
        self._group_idx = require_int(group_idx, "group_idx", minimum=0)
        self._renew_margin_ms = require_int(renew_margin_ms, "renew_margin_ms", minimum=0)
        self._pinned_by_lease: dict[int, int] = {}

    def pin_for_transfer(
        self, block_id: int, owner_id: str, ttl_ms: int, now_ms: int
    ) -> LeaseHandle | None:
        """Acquire a ``BLOCK_TRANSFER_PIN`` lease and pin ``block_id`` in the local pool."""
        key: LockKeyTuple = (
            LockScope.BLOCK_TRANSFER_PIN,
            f"{self._node_id}:g{self._group_idx}:b{block_id}",
        )
        reply = self._mutex.acquire(key, owner_id, ttl_ms, now_ms)
        handle = reply.to_handle(key)
        if handle is None:
            return None
        self._pool.pin(block_id)
        self._pinned_by_lease[handle.lease_id] = block_id
        return handle

    def assert_writable(self, handle: LeaseHandle, now_ms: int) -> bool:
        """Return ``True`` only if both local self-fencing and coordinator fence are valid."""
        if not handle.is_locally_valid(now_ms, self._renew_margin_ms):
            return False
        return self._mutex.verify_fence(handle.key, handle.owner_id, handle.fence_epoch, now_ms)

    def release_pin(self, handle: LeaseHandle, now_ms: int) -> bool:
        """Release the lease and unpin the associated block if still held by this guard."""
        reply = self._mutex.release(handle.lease_id, handle.owner_id, handle.fence_epoch, now_ms)
        block_id = self._pinned_by_lease.pop(handle.lease_id, None)
        if block_id is not None and self._pool.is_pinned(block_id):
            self._pool.unpin(block_id)
        return reply.granted

    def handle_expired(self, expired: Sequence[ExpiredLease]) -> int:
        """Unpin every block whose ``BLOCK_TRANSFER_PIN`` lease expired (worker crash recovery)."""
        unpinned = 0
        for item in expired:
            block_id = self._pinned_by_lease.pop(item.lease_id, None)
            if block_id is not None and self._pool.is_pinned(block_id):
                self._pool.unpin(block_id)
                unpinned += 1
        return unpinned
