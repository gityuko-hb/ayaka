"""Prefill and Decode role coordinators for M12 P/D disaggregation.

Isolates all cluster handoff states outside Local-first :class:`RequestStatus`:
- P-node: ``PREFILLING -> TRANSFERRING -> TRANSFER_DONE`` (holds ``BlockPool.pin()`` until
  ``PDMutex.handoff()`` succeeds or TTL expires).
- D-node: ``BOOTSTRAPPING -> RECEIVING_KV -> READY_TO_DECODE`` (validates ``fence_epoch`` on
  every incoming transfer payload).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from ayaka.cluster.pd_mutex import (
    ExpiredLease,
    FencedTransferGuard,
    LeaseHandle,
    LockScope,
    PDMutex,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np
    from numpy.typing import NDArray

    from ayaka.cluster.transfer import TransferPlan
    from ayaka.kvcache.blocks import BlockPool

__all__ = [
    "ClusterRole",
    "DecodeRoleCoordinator",
    "DecodeTransferState",
    "KVTransferPayload",
    "PDTransferRecord",
    "PrefillRoleCoordinator",
    "PrefillTransferState",
]


class ClusterRole(StrEnum):
    """Node execution role: single-node ``FUSED`` or disaggregated ``PREFILL`` / ``DECODE``."""

    FUSED = "fused"
    PREFILL = "prefill"
    DECODE = "decode"


class PrefillTransferState(StrEnum):
    """P-node handoff FSM state."""

    PREFILLING = "prefilling"
    TRANSFERRING = "transferring"
    TRANSFER_DONE = "transfer_done"
    ABORTED = "aborted"


class DecodeTransferState(StrEnum):
    """D-node handoff FSM state."""

    BOOTSTRAPPING = "bootstrapping"
    RECEIVING_KV = "receiving_kv"
    READY_TO_DECODE = "ready_to_decode"
    ABORTED = "aborted"


@dataclass(frozen=True, slots=True)
class KVTransferPayload:
    """Fenced KV + first-token payload shipped from a Prefill worker to a Decode worker."""

    request_id: str
    prefill_node: str
    fence_epoch: int
    prompt_tokens: tuple[int, ...]
    first_token: int
    kv_by_group: tuple[NDArray[np.float32], ...]
    transfer_plan: TransferPlan
    recurrent_state: NDArray[np.float32] | None = None


@dataclass(slots=True)
class PDTransferRecord:
    """In-flight transfer bookkeeping owned by a P or D coordinator."""

    request_id: str
    prefill_node: str
    decode_node: str | None
    handoff_handle: LeaseHandle | None
    fence_epoch: int
    prefill_state: PrefillTransferState
    decode_state: DecodeTransferState
    pin_handles: list[tuple[int, LeaseHandle]] = field(
        default_factory=list[tuple[int, LeaseHandle]]
    )
    first_token: int | None = None


class PrefillRoleCoordinator:
    """Coordinates P-node prefill, block pinning, fenced transfer, and P -> D handoff."""

    def __init__(
        self,
        node_id: str,
        mutex: PDMutex,
        pools: Sequence[BlockPool],
        *,
        handoff_ttl_ms: int = 500,
        pin_ttl_ms: int = 500,
        renew_margin_ms: int = 50,
    ) -> None:
        if not pools:
            raise ValueError("PrefillRoleCoordinator requires at least one BlockPool")
        self._node_id = node_id
        self._mutex = mutex
        self._pools = tuple(pools)
        self._handoff_ttl_ms = handoff_ttl_ms
        self._pin_ttl_ms = pin_ttl_ms
        self._guards = tuple(
            FencedTransferGuard(
                mutex, pool, node_id=node_id, group_idx=g, renew_margin_ms=renew_margin_ms
            )
            for g, pool in enumerate(self._pools)
        )
        self._records: dict[str, PDTransferRecord] = {}

    @property
    def role(self) -> ClusterRole:
        return ClusterRole.PREFILL

    @property
    def node_id(self) -> str:
        return self._node_id

    @property
    def active_records(self) -> Mapping[str, PDTransferRecord]:
        return self._records

    def begin_prefill(self, request_id: str, *, now_ms: int) -> PDTransferRecord:
        """Acquire the fenced ``REQUEST_HANDOFF`` lease and enter ``PREFILLING``."""
        if request_id in self._records:
            raise RuntimeError(f"prefill transfer {request_id!r} already active")
        key = (LockScope.REQUEST_HANDOFF, request_id)
        reply = self._mutex.acquire(key, self._node_id, self._handoff_ttl_ms, now_ms)
        handle = reply.to_handle(key)
        if handle is None:
            raise RuntimeError(
                f"failed to acquire REQUEST_HANDOFF for {request_id!r}; "
                f"held by {reply.current_owner!r}"
            )
        rec = PDTransferRecord(
            request_id=request_id,
            prefill_node=self._node_id,
            decode_node=None,
            handoff_handle=handle,
            fence_epoch=handle.fence_epoch,
            prefill_state=PrefillTransferState.PREFILLING,
            decode_state=DecodeTransferState.BOOTSTRAPPING,
        )
        self._records[request_id] = rec
        return rec

    def stage_transfer(
        self,
        request_id: str,
        *,
        decode_node: str,
        block_ids_per_group: Sequence[Sequence[int]],
        first_token: int,
        now_ms: int,
    ) -> int:
        """Pin all source blocks in local ``BlockPool``s and transition to ``TRANSFERRING``."""
        rec = self._records.get(request_id)
        if rec is None or rec.handoff_handle is None:
            raise KeyError(f"unknown prefill transfer {request_id!r}")
        if rec.prefill_state is not PrefillTransferState.PREFILLING:
            raise RuntimeError(f"transfer {request_id!r} not in PREFILLING state")
        if len(block_ids_per_group) != len(self._guards):
            raise ValueError("block_ids_per_group must match pool count")

        acquired: list[tuple[int, LeaseHandle]] = []
        for g, block_ids in enumerate(block_ids_per_group):
            guard = self._guards[g]
            for bid in block_ids:
                pin_handle = guard.pin_for_transfer(bid, self._node_id, self._pin_ttl_ms, now_ms)
                if pin_handle is None:
                    for undo_g, undo_h in acquired:
                        self._guards[undo_g].release_pin(undo_h, now_ms)
                    raise RuntimeError(f"failed to pin block ({g}, {bid}) for {request_id!r}")
                acquired.append((g, pin_handle))

        rec.decode_node = decode_node
        rec.pin_handles = acquired
        rec.first_token = first_token
        rec.prefill_state = PrefillTransferState.TRANSFERRING
        rec.decode_state = DecodeTransferState.RECEIVING_KV
        return rec.fence_epoch

    def complete_handoff(
        self,
        request_id: str,
        *,
        decode_ttl_ms: int = 500,
        now_ms: int,
    ) -> LeaseHandle:
        """Hand off lease ``P -> D``, release all ``BLOCK_TRANSFER_PIN``s, and unpin pools."""
        rec = self._records.get(request_id)
        if rec is None or rec.handoff_handle is None or rec.decode_node is None:
            raise KeyError(f"unknown transferring request {request_id!r}")
        if rec.prefill_state is not PrefillTransferState.TRANSFERRING:
            raise RuntimeError(f"transfer {request_id!r} not in TRANSFERRING state")

        reply = self._mutex.handoff(
            rec.handoff_handle.lease_id,
            self._node_id,
            rec.decode_node,
            rec.fence_epoch,
            decode_ttl_ms,
            now_ms,
        )
        new_handle = reply.to_handle(rec.handoff_handle.key)
        self._unpin_record(rec, now_ms)
        if new_handle is None:
            rec.prefill_state = PrefillTransferState.ABORTED
            raise RuntimeError(f"PDMutex handoff failed for {request_id!r}")

        rec.handoff_handle = new_handle
        rec.fence_epoch = new_handle.fence_epoch
        rec.prefill_state = PrefillTransferState.TRANSFER_DONE
        rec.decode_state = DecodeTransferState.READY_TO_DECODE
        del self._records[request_id]
        return new_handle

    def abort_request(self, request_id: str, *, now_ms: int) -> None:
        """Abort one transfer and unpin all of its blocks."""
        rec = self._records.pop(request_id, None)
        if rec is None:
            return
        self._unpin_record(rec, now_ms)
        if rec.handoff_handle is not None:
            self._mutex.release(rec.handoff_handle.lease_id, self._node_id, rec.fence_epoch, now_ms)
        rec.prefill_state = PrefillTransferState.ABORTED

    def reap_expired(self, expired: Sequence[ExpiredLease]) -> int:
        """Unpin any blocks whose transfer pin lease expired."""
        return sum(guard.handle_expired(expired) for guard in self._guards)

    def close(self, *, now_ms: int) -> None:
        """Close coordinator cleanly, aborting active transfers so ``pinned_count == 0``."""
        for req_id in list(self._records):
            self.abort_request(req_id, now_ms=now_ms)

    def _unpin_record(self, rec: PDTransferRecord, now_ms: int) -> None:
        for g, handle in rec.pin_handles:
            self._guards[g].release_pin(handle, now_ms)
        rec.pin_handles.clear()


class DecodeRoleCoordinator:
    """Coordinates D-node bootstrap, fenced KV reception, and transition to ``READY_TO_DECODE``."""

    def __init__(self, node_id: str, mutex: PDMutex) -> None:
        self._node_id = node_id
        self._mutex = mutex
        self._records: dict[str, PDTransferRecord] = {}
        self._received_payloads: dict[str, KVTransferPayload] = {}

    @property
    def role(self) -> ClusterRole:
        return ClusterRole.DECODE

    @property
    def node_id(self) -> str:
        return self._node_id

    def bootstrap(self, request_id: str, *, prefill_node: str, expected_fence: int) -> None:
        """Reserve D-node tracking slot for an incoming transfer."""
        self._records[request_id] = PDTransferRecord(
            request_id=request_id,
            prefill_node=prefill_node,
            decode_node=self._node_id,
            handoff_handle=None,
            fence_epoch=expected_fence,
            prefill_state=PrefillTransferState.PREFILLING,
            decode_state=DecodeTransferState.BOOTSTRAPPING,
        )

    def receive_kv(self, payload: KVTransferPayload, *, now_ms: int) -> bool:
        """Validate fence epoch and accept a KV payload; returns ``False`` on stale fence."""
        rec = self._records.get(payload.request_id)
        if rec is None or rec.decode_state is not DecodeTransferState.BOOTSTRAPPING:
            return False
        if payload.fence_epoch != rec.fence_epoch:
            return False
        key = (LockScope.REQUEST_HANDOFF, payload.request_id)
        if not self._mutex.verify_fence(key, payload.prefill_node, payload.fence_epoch, now_ms):
            return False
        rec.decode_state = DecodeTransferState.RECEIVING_KV
        rec.first_token = payload.first_token
        self._received_payloads[payload.request_id] = payload
        return True

    def accept_handoff(self, request_id: str, handle: LeaseHandle, *, now_ms: int) -> bool:
        """Complete transition to ``READY_TO_DECODE`` after P -> D handoff."""
        rec = self._records.get(request_id)
        if rec is None or rec.decode_state is not DecodeTransferState.RECEIVING_KV:
            return False
        if handle.owner_id != self._node_id or handle.fence_epoch <= rec.fence_epoch:
            return False
        if not self._mutex.verify_fence(handle.key, self._node_id, handle.fence_epoch, now_ms):
            return False
        rec.handoff_handle = handle
        rec.fence_epoch = handle.fence_epoch
        rec.prefill_state = PrefillTransferState.TRANSFER_DONE
        rec.decode_state = DecodeTransferState.READY_TO_DECODE
        return True

    def payload_of(self, request_id: str) -> KVTransferPayload | None:
        """Retrieve the validated KV payload ready for decode."""
        rec = self._records.get(request_id)
        if rec is None or rec.decode_state is not DecodeTransferState.READY_TO_DECODE:
            return None
        return self._received_payloads.get(request_id)

    def finish_request(self, request_id: str, *, now_ms: int) -> None:
        """Release the D-node's handoff lease and drop payload references."""
        rec = self._records.pop(request_id, None)
        self._received_payloads.pop(request_id, None)
        if rec is not None and rec.handoff_handle is not None:
            self._mutex.release(rec.handoff_handle.lease_id, self._node_id, rec.fence_epoch, now_ms)

    def close(self, *, now_ms: int) -> None:
        """Release all remaining decode leases cleanly on disconnect/shutdown."""
        for req_id in list(self._records):
            self.finish_request(req_id, now_ms=now_ms)
