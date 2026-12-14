"""2-phase Peer KV sharing directory (``kSoft`` hint -> ``kHard`` pin via ``PDMutex``).

Peers advertise cached block digests as lightweight ``kSoft`` hints with short TTLs (zero
VRAM pinning). Before fetching a block over RDMA/TCP, a requester upgrades the hint to a
``kHard`` lease by acquiring ``LockScope.BLOCK_TRANSFER_PIN`` through :class:`PDMutex`, which
pins the block in the owning peer's :class:`BlockPool` until transfer completes or TTL expires.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from ayaka.cluster.pd_mutex import FencedTransferGuard, LeaseHandle, PDMutex
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.kvcache.blocks import BlockPool

__all__ = [
    "HardPeerLease",
    "PeerDirectory",
    "PeerLeaseKind",
    "SoftHint",
]


class PeerLeaseKind(StrEnum):
    """Strength of a peer KV sharing lease."""

    SOFT = "kSoft"
    HARD = "kHard"


@dataclass(frozen=True, slots=True)
class SoftHint:
    """Short-TTL best-effort discovery hint (no VRAM pin)."""

    peer_node: str
    group_idx: int
    block_id: int
    digest: bytes
    expires_at_ms: int
    kind: PeerLeaseKind = PeerLeaseKind.SOFT


@dataclass(frozen=True, slots=True)
class HardPeerLease:
    """Fenced ``kHard`` lease pinning a peer's physical block via ``PDMutex``."""

    peer_node: str
    group_idx: int
    block_id: int
    digest: bytes
    requester_id: str
    lease_handle: LeaseHandle
    kind: PeerLeaseKind = PeerLeaseKind.HARD


class PeerDirectory:
    """Tracks ``kSoft`` peer hints and upgrades them to ``kHard`` pins via ``PDMutex``."""

    def __init__(self, mutex: PDMutex, *, renew_margin_ms: int = 50) -> None:
        self._mutex = mutex
        self._renew_margin_ms = require_int(renew_margin_ms, "renew_margin_ms", minimum=0)
        self._guards: dict[tuple[str, int], FencedTransferGuard] = {}
        self._soft: dict[bytes, list[SoftHint]] = {}
        self._hard: dict[int, HardPeerLease] = {}

    @property
    def active_hard_leases(self) -> int:
        """Number of currently pinned ``kHard`` peer transfer leases."""
        return len(self._hard)

    def register_peer(self, node_id: str, pools: Sequence[BlockPool]) -> None:
        """Attach a peer node's per-group :class:`BlockPool`s for ``kHard`` pinning."""
        if not node_id or not pools:
            raise ValueError("node_id must be non-empty and pools non-empty")
        for g, pool in enumerate(pools):
            self._guards[(node_id, g)] = FencedTransferGuard(
                self._mutex,
                pool,
                node_id=node_id,
                group_idx=g,
                renew_margin_ms=self._renew_margin_ms,
            )

    def advertise(
        self,
        node_id: str,
        group_idx: int,
        block_id: int,
        digest: bytes,
        *,
        ttl_ms: int,
        now_ms: int,
    ) -> SoftHint:
        """Publish a ``kSoft`` hint (does NOT pin ``block_id`` in VRAM)."""
        ttl = require_int(ttl_ms, "ttl_ms", minimum=1)
        hint = SoftHint(
            peer_node=node_id,
            group_idx=group_idx,
            block_id=block_id,
            digest=digest,
            expires_at_ms=now_ms + ttl,
        )
        bucket = self._soft.setdefault(digest, [])
        bucket[:] = [
            h
            for h in bucket
            if not (h.peer_node == node_id and h.group_idx == group_idx and h.block_id == block_id)
        ]
        bucket.append(hint)
        return hint

    def lookup(self, digests: Sequence[bytes], *, now_ms: int) -> tuple[SoftHint | None, ...]:
        """Look up live ``kSoft`` hints for ``digests``, pruning expired hints."""
        out: list[SoftHint | None] = []
        for digest in digests:
            bucket = self._soft.get(digest)
            if not bucket:
                out.append(None)
                continue
            bucket[:] = [h for h in bucket if h.expires_at_ms > now_ms]
            out.append(bucket[0] if bucket else None)
        return tuple(out)

    def pin_hard(
        self,
        hint: SoftHint,
        *,
        requester_id: str,
        ttl_ms: int,
        now_ms: int,
    ) -> HardPeerLease | None:
        """Upgrade a ``kSoft`` hint to a ``kHard`` pin via ``PDMutex`` + peer ``BlockPool.pin``."""
        if hint.expires_at_ms <= now_ms:
            return None
        guard = self._guards.get((hint.peer_node, hint.group_idx))
        if guard is None:
            raise KeyError(f"peer ({hint.peer_node!r}, group={hint.group_idx}) is not registered")
        handle = guard.pin_for_transfer(hint.block_id, requester_id, ttl_ms, now_ms)
        if handle is None:
            return None
        hard = HardPeerLease(
            peer_node=hint.peer_node,
            group_idx=hint.group_idx,
            block_id=hint.block_id,
            digest=hint.digest,
            requester_id=requester_id,
            lease_handle=handle,
        )
        self._hard[handle.lease_id] = hard
        return hard

    def unpin_hard(self, lease: HardPeerLease, *, now_ms: int) -> bool:
        """Release a ``kHard`` lease and unpin the peer's ``BlockPool`` block."""
        guard = self._guards.get((lease.peer_node, lease.group_idx))
        if guard is None:
            return False
        self._hard.pop(lease.lease_handle.lease_id, None)
        return guard.release_pin(lease.lease_handle, now_ms)

    def reap_expired(self, now_ms: int) -> int:
        """Prune expired ``kSoft`` hints and unpin any ``kHard`` leases whose TTL elapsed."""
        for digest in list(self._soft):
            live = [h for h in self._soft[digest] if h.expires_at_ms > now_ms]
            if live:
                self._soft[digest] = live
            else:
                del self._soft[digest]
        expired = self._mutex.expire_tick(now_ms)
        unpinned = 0
        for ev in expired:
            hard = self._hard.pop(ev.lease_id, None)
            if hard is not None:
                guard = self._guards.get((hard.peer_node, hard.group_idx))
                if guard is not None:
                    unpinned += guard.handle_expired((ev,))
        return unpinned
