"""Decode-node pre-admission KV headroom gate and backpressure controller (M12 P/D)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from ayaka.kvcache.blocks import BlockPool

__all__ = ["DecodeAdmissionGate", "HeadroomReservation"]


@dataclass(frozen=True, slots=True)
class HeadroomReservation:
    """Blocks pre-reserved and pinned on a Decode worker for an incoming P -> D transfer."""

    request_id: str
    fence_epoch: int
    block_ids: tuple[int, ...]
    expires_at_ms: int


class DecodeAdmissionGate:
    """Enforces D-node VRAM headroom reservation & backpressure before P-node prefill starts.

    Prevents P-node compute waste and D-node OOM deadlocks by reserving and pinning
    target blocks upfront while total occupancy stays below ``high_watermark``.
    """

    def __init__(
        self,
        pool: BlockPool,
        *,
        high_watermark: float = 0.85,
        reservation_ttl_ms: int = 2000,
    ) -> None:
        if not 0.0 < high_watermark <= 1.0:
            raise ValueError(f"high_watermark must be in (0, 1], got {high_watermark}")
        self._pool = pool
        self._high_watermark = float(high_watermark)
        self._ttl_ms = require_int(reservation_ttl_ms, "reservation_ttl_ms", minimum=1)
        self._reservations: dict[str, HeadroomReservation] = {}

    @property
    def active_reservations(self) -> int:
        return len(self._reservations)

    @property
    def occupancy_ratio(self) -> float:
        usable = max(1, self._pool.num_blocks - 1)
        in_use = usable - self._pool.free_count
        return in_use / usable

    def reserve(
        self,
        request_id: str,
        *,
        num_blocks: int,
        fence_epoch: int,
        now_ms: int,
    ) -> HeadroomReservation | None:
        """Reserve ``num_blocks`` on D-node if headroom allows; returns ``None`` under pressure."""
        self.reap_expired(now_ms)
        if request_id in self._reservations:
            return self._reservations[request_id]
        n = require_int(num_blocks, "num_blocks", minimum=1)
        usable = max(1, self._pool.num_blocks - 1)
        projected_used = (usable - self._pool.free_count) + n
        if (projected_used / usable) > self._high_watermark or self._pool.free_count < n:
            return None

        allocated: list[int] = []
        try:
            for _ in range(n):
                bid = self._pool.allocate()
                self._pool.pin(bid)
                allocated.append(bid)
        except Exception:
            for bid in allocated:
                if self._pool.is_pinned(bid):
                    self._pool.unpin(bid)
                self._pool.free(bid)
            return None

        res = HeadroomReservation(
            request_id=request_id,
            fence_epoch=fence_epoch,
            block_ids=tuple(allocated),
            expires_at_ms=now_ms + self._ttl_ms,
        )
        self._reservations[request_id] = res
        return res

    def commit(self, request_id: str) -> tuple[int, ...] | None:
        """Transition reserved blocks into active decode ownership and unpin transfer guards."""
        res = self._reservations.pop(request_id, None)
        if res is None:
            return None
        for bid in res.block_ids:
            if self._pool.is_pinned(bid):
                self._pool.unpin(bid)
        return res.block_ids

    def abort(self, request_id: str) -> bool:
        """Cancel a reservation, unpinning and freeing all reserved blocks cleanly."""
        res = self._reservations.pop(request_id, None)
        if res is None:
            return False
        for bid in res.block_ids:
            if self._pool.is_pinned(bid):
                self._pool.unpin(bid)
            self._pool.free(bid)
        return True

    def reap_expired(self, now_ms: int) -> int:
        """Release any reservations whose P-node crashed before handoff completed."""
        expired = [
            req_id for req_id, res in self._reservations.items() if res.expires_at_ms <= now_ms
        ]
        for req_id in expired:
            self.abort(req_id)
        return len(expired)

    def close(self) -> None:
        """Release all remaining reservations so ``BlockPool.pinned_count == 0``."""
        for req_id in list(self._reservations):
            self.abort(req_id)
