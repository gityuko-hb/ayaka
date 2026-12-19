"""L3 external KV storage protocol with HostCodec compression, PressureGate, and Quarantine.

Provides:
- :class:`L3Store`: async-ready contract (``query``, ``get``, ``put``, ``cancel``).
- :class:`L3PressureGate`: hysteresis gate ``(high, low)`` enforcing ``put <= max_ops // 2``
  so background uploads never starve interactive fetches.
- :class:`L3Quarantine`: protects host buffer slots of failed/cancelled ops until DMA retires.
- :class:`InMemoryL3Store`: reference L3 backend supporting ``RawHostCodec``, ``Fp8HostCodec``,
  and ``WhtInt4HostCodec``, O(1) tombstone cancellation, bounded FIFO negative/published caches,
  and optional ``PDMutex`` ``L3_OBJECT_WRITE`` upload deduplication.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ayaka.cluster.pd_mutex import LockScope, PDMutex
from ayaka.kvcache.codecs import HostCodec, resolve_host_codec
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor

    from ayaka.kvcache.storage.spec import KVSpec, LatentKVSpec

__all__ = [
    "InMemoryL3Store",
    "L3OpKind",
    "L3OpRecord",
    "L3PressureGate",
    "L3Quarantine",
    "L3Store",
]


class L3OpKind(StrEnum):
    """Kind of L3 external storage operation."""

    QUERY = "query"
    GET = "get"
    PUT = "put"


@dataclass(slots=True)
class L3OpRecord:
    """Tracked command in the O(1) tombstone buffer."""

    op_id: int
    kind: L3OpKind
    digests: tuple[bytes, ...]
    host_slots: tuple[int, ...]
    codec_name: str
    tombstoned: bool = False


class L3PressureGate:
    """Hysteresis gate ``(high, low)`` capping ``put <= max_ops // 2`` to avoid starving ``get``."""

    def __init__(self, max_ops: int, high: int, low: int) -> None:
        max_o = require_int(max_ops, "max_ops", minimum=2)
        hi = require_int(high, "high", minimum=1)
        lo = require_int(low, "low", minimum=0)
        if not (0 <= lo < hi <= max_o):
            raise ValueError(f"require 0 <= low ({lo}) < high ({hi}) <= max_ops ({max_o})")
        self._max_ops = max_o
        self._high = hi
        self._low = lo
        self._in_flight_get = 0
        self._in_flight_put = 0
        self._shedding_puts = False
        self._dropped_puts = 0

    @property
    def in_flight_total(self) -> int:
        return self._in_flight_get + self._in_flight_put

    @property
    def in_flight_get(self) -> int:
        return self._in_flight_get

    @property
    def in_flight_put(self) -> int:
        return self._in_flight_put

    @property
    def put_cap(self) -> int:
        return self._max_ops // 2

    @property
    def is_shedding_puts(self) -> bool:
        return self._shedding_puts

    @property
    def dropped_puts(self) -> int:
        return self._dropped_puts

    def try_admit_get(self) -> bool:
        if self.in_flight_total >= self._max_ops:
            return False
        self._in_flight_get += 1
        self._refresh()
        return True

    def try_admit_put(self) -> bool:
        if (
            self._shedding_puts
            or self._in_flight_put >= self.put_cap
            or self.in_flight_total >= self._max_ops
        ):
            self._dropped_puts += 1
            return False
        self._in_flight_put += 1
        self._refresh()
        return True

    def release(self, kind: L3OpKind) -> None:
        if kind is L3OpKind.GET:
            self._in_flight_get = max(0, self._in_flight_get - 1)
        elif kind is L3OpKind.PUT:
            self._in_flight_put = max(0, self._in_flight_put - 1)
        self._refresh()

    def _refresh(self) -> None:
        total = self.in_flight_total
        if total >= self._high:
            self._shedding_puts = True
        elif total <= self._low:
            self._shedding_puts = False


class L3Quarantine:
    """Tracks host slots pinned in quarantine after failed/cancelled DMA until retired."""

    def __init__(self) -> None:
        self._by_slot: dict[int, int] = {}
        self._by_op: dict[int, list[int]] = {}

    @property
    def count(self) -> int:
        return len(self._by_slot)

    def is_quarantined(self, host_slot: int) -> bool:
        return host_slot in self._by_slot

    def quarantine_op(self, op_id: int, host_slots: Sequence[int]) -> None:
        if not host_slots:
            return
        bucket = self._by_op.setdefault(op_id, [])
        for slot in host_slots:
            self._by_slot[slot] = op_id
            if slot not in bucket:
                bucket.append(slot)

    def retire_dma(self, op_id: int) -> tuple[int, ...]:
        """Mark DMA retired for ``op_id`` and return the host slots safe to reuse."""
        slots = self._by_op.pop(op_id, None)
        if not slots:
            return ()
        released: list[int] = []
        for slot in slots:
            if self._by_slot.get(slot) == op_id:
                del self._by_slot[slot]
                released.append(slot)
        return tuple(released)


@runtime_checkable
class L3Store(Protocol):
    """Contract for external L3 KV object/NVMe storage backends."""

    def query(self, digests: Sequence[bytes]) -> tuple[bool, ...]:
        """Return per-digest presence flags in L3."""
        ...

    def get(
        self,
        digests: Sequence[bytes],
        dst_host_slots: Sequence[int],
    ) -> int | None:
        """Schedule an L3 fetch into ``dst_host_slots``; returns ``op_id`` or ``None``."""
        ...

    def put(
        self,
        digests: Sequence[bytes],
        src_host_slots: Sequence[int],
        codec: HostCodec | str = "raw",
    ) -> int | None:
        """Schedule or execute an L3 upload using ``codec``; returns ``op_id`` or ``None``."""
        ...

    def cancel(self, op_id: int, *, dma_in_flight: bool = False) -> bool:
        """Cancel ``op_id`` in O(1), quarantining host slots if DMA is still in flight."""
        ...


@dataclass(frozen=True, slots=True)
class _StoredObject:
    codec_name: str
    k_encoded: Tensor
    v_encoded: Tensor
    encoded_bytes: int


class InMemoryL3Store:
    """In-process L3 KV store supporting ``HostCodec``, ``L3PressureGate``, and ``L3Quarantine``."""

    def __init__(
        self,
        spec: KVSpec | LatentKVSpec,
        *,
        max_ops: int = 16,
        pressure_high: int = 12,
        pressure_low: int = 6,
        negative_capacity: int = 4096,
        published_capacity: int = 4096,
        mutex: PDMutex | None = None,
        owner_id: str = "l3-node-0",
    ) -> None:
        self._spec = spec
        self._pressure = L3PressureGate(max_ops, pressure_high, pressure_low)
        self._quarantine = L3Quarantine()
        self._negative_cap = require_int(negative_capacity, "negative_capacity", minimum=1)
        self._published_cap = require_int(published_capacity, "published_capacity", minimum=1)
        self._negative: OrderedDict[bytes, bool] = OrderedDict()
        self._published: OrderedDict[bytes, bool] = OrderedDict()
        self._objects: dict[bytes, _StoredObject] = {}
        self._ops: dict[int, L3OpRecord] = {}
        self._next_op_id = 1
        self._mutex = mutex
        self._owner_id = owner_id

    @property
    def pressure_gate(self) -> L3PressureGate:
        return self._pressure

    @property
    def quarantine(self) -> L3Quarantine:
        return self._quarantine

    @property
    def stored_count(self) -> int:
        return len(self._objects)

    def is_negative(self, digest: bytes) -> bool:
        return digest in self._negative

    def is_published(self, digest: bytes) -> bool:
        return digest in self._published

    def encoded_bytes_of(self, digest: bytes) -> int | None:
        obj = self._objects.get(digest)
        return obj.encoded_bytes if obj is not None else None

    def query(self, digests: Sequence[bytes]) -> tuple[bool, ...]:
        out: list[bool] = []
        for digest in digests:
            present = digest in self._objects
            if not present:
                self._record_negative(digest)
            out.append(present)
        return tuple(out)

    def get(
        self,
        digests: Sequence[bytes],
        dst_host_slots: Sequence[int],
    ) -> int | None:
        if len(digests) != len(dst_host_slots):
            raise ValueError("digests and dst_host_slots must have equal length")
        if not self._pressure.try_admit_get():
            return None
        op_id = self._alloc_op_id()
        self._ops[op_id] = L3OpRecord(
            op_id=op_id,
            kind=L3OpKind.GET,
            digests=tuple(digests),
            host_slots=tuple(dst_host_slots),
            codec_name="",
        )
        return op_id

    def put(
        self,
        digests: Sequence[bytes],
        src_host_slots: Sequence[int],
        codec: HostCodec | str = "raw",
    ) -> int | None:
        if len(digests) != len(src_host_slots):
            raise ValueError("digests and src_host_slots must have equal length")
        resolved = resolve_host_codec(codec)
        if not resolved.supports(self._spec):
            raise ValueError(
                f"codec {resolved.name!r} does not support {type(self._spec).__name__}"
            )
        if all(d in self._published for d in digests):
            return None
        if not self._pressure.try_admit_put():
            return None
        op_id = self._alloc_op_id()
        self._ops[op_id] = L3OpRecord(
            op_id=op_id,
            kind=L3OpKind.PUT,
            digests=tuple(digests),
            host_slots=tuple(src_host_slots),
            codec_name=resolved.name,
        )
        return op_id

    def execute_put_tensors(
        self,
        op_id: int,
        slot_tensors: Mapping[int, tuple[Tensor, Tensor]],
        *,
        codec: HostCodec | str = "raw",
        now_ms: int = 0,
        lease_ttl_ms: int = 500,
    ) -> bool:
        """Encode ``slot_tensors`` via ``codec`` (deduplicated with ``PDMutex``) and store in L3."""
        rec = self._ops.get(op_id)
        if rec is None or rec.tombstoned or rec.kind is not L3OpKind.PUT:
            return False
        resolved = resolve_host_codec(codec)
        if not resolved.supports(self._spec):
            self._fail_op(rec)
            return False

        for digest, slot in zip(rec.digests, rec.host_slots, strict=True):
            pair = slot_tensors.get(slot)
            if pair is None:
                self._fail_op(rec)
                return False
            lease = None
            if self._mutex is not None:
                key = (LockScope.L3_OBJECT_WRITE, digest.hex())
                reply = self._mutex.acquire(key, self._owner_id, lease_ttl_ms, now_ms)
                lease = reply.to_handle(key)
                if lease is None:
                    continue
            try:
                k_buf, v_buf, _ = resolved.alloc_host_pair(
                    self._spec, 1, pinned=False, allow_pageable=True
                )
                resolved.encode_into(pair[0], pair[1], k_buf[0], v_buf[0])
                nbytes = int(
                    k_buf.numel() * k_buf.element_size() + v_buf.numel() * v_buf.element_size()
                )
                self._objects[digest] = _StoredObject(
                    codec_name=resolved.name,
                    k_encoded=k_buf[0],
                    v_encoded=v_buf[0],
                    encoded_bytes=nbytes,
                )
                self._record_published(digest)
            finally:
                if self._mutex is not None and lease is not None:
                    self._mutex.release(lease.lease_id, self._owner_id, lease.fence_epoch, now_ms)

        rec.tombstoned = True
        self._pressure.release(L3OpKind.PUT)
        return True

    def execute_get_tensors(
        self,
        op_id: int,
        dst_slot_tensors: Mapping[int, tuple[Tensor, Tensor]],
    ) -> bool:
        """Decode stored L3 objects back into ``dst_slot_tensors`` using their stored codecs."""
        rec = self._ops.get(op_id)
        if rec is None or rec.tombstoned or rec.kind is not L3OpKind.GET:
            return False
        for digest, slot in zip(rec.digests, rec.host_slots, strict=True):
            stored = self._objects.get(digest)
            dst = dst_slot_tensors.get(slot)
            if stored is None or dst is None:
                if stored is None:
                    self._record_negative(digest)
                self._fail_op(rec)
                return False
            codec = resolve_host_codec(stored.codec_name)
            codec.decode_into(stored.k_encoded, stored.v_encoded, dst[0], dst[1])
        rec.tombstoned = True
        self._pressure.release(L3OpKind.GET)
        return True

    def cancel(self, op_id: int, *, dma_in_flight: bool = False) -> bool:
        """O(1) tombstone cancel; quarantines host slots whenever ``dma_in_flight`` is True."""
        rec = self._ops.get(op_id)
        if rec is None or rec.tombstoned:
            return False
        rec.tombstoned = True
        if dma_in_flight:
            self._quarantine.quarantine_op(op_id, rec.host_slots)
        self._pressure.release(rec.kind)
        return True

    def retire_dma(self, op_id: int) -> tuple[int, ...]:
        """Confirm DMA retirement for ``op_id`` and return released host slots."""
        return self._quarantine.retire_dma(op_id)

    def _fail_op(self, rec: L3OpRecord) -> None:
        rec.tombstoned = True
        self._quarantine.quarantine_op(rec.op_id, rec.host_slots)
        self._pressure.release(rec.kind)

    def _alloc_op_id(self) -> int:
        op_id = self._next_op_id
        self._next_op_id += 1
        return op_id

    def _record_negative(self, digest: bytes) -> None:
        if digest in self._negative:
            return
        if len(self._negative) >= self._negative_cap:
            self._negative.popitem(last=False)
        self._negative[digest] = True

    def _record_published(self, digest: bytes) -> None:
        self._negative.pop(digest, None)
        if digest in self._published:
            return
        if len(self._published) >= self._published_cap:
            self._published.popitem(last=False)
        self._published[digest] = True
