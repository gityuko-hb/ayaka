"""Epoch checks for a single coordinator with a monotonic clock."""

from dataclasses import dataclass

from ayaka.utils.validation import require_int

__all__ = ["RequestLease", "RequestLeases"]


@dataclass(frozen=True, slots=True)
class RequestLease:
    """The current owner may write strictly before the expiry time."""

    request_id: str
    owner: str
    epoch: int
    expires_at_ms: int


class RequestLeases:
    """Single-threaded local authority. Epochs are valid for this instance only."""

    def __init__(self) -> None:
        self._leases: dict[str, RequestLease] = {}
        self._superseded: list[RequestLease] = []
        self._epoch = 0
        self._now_ms = 0

    def _advance(self, now_ms: int) -> None:
        self._now_ms = require_int(now_ms, "now_ms", minimum=self._now_ms)

    def acquire(
        self, request_id: str, owner: str, *, ttl_ms: int, now_ms: int
    ) -> RequestLease | None:
        """Grant a new epoch if the request is free or its lease expired."""
        if not request_id.strip() or not owner.strip():
            raise ValueError("request and owner must have a name")
        require_int(ttl_ms, "ttl_ms", minimum=1)
        self._advance(now_ms)
        current = self._leases.get(request_id)
        if current is not None and now_ms < current.expires_at_ms:
            return None
        if current is not None:
            self._superseded.append(current)
        self._epoch += 1
        lease = RequestLease(request_id, owner, self._epoch, now_ms + ttl_ms)
        self._leases[request_id] = lease
        return lease

    def current(self, lease: RequestLease, *, now_ms: int) -> bool:
        """Check the exact grant, including owner, epoch and deadline."""
        self._advance(now_ms)
        return self._leases.get(lease.request_id) is lease and now_ms < lease.expires_at_ms

    def release(self, lease: RequestLease, *, now_ms: int) -> bool:
        """Ignore stale releases so a former owner cannot evict a new one."""
        if not self.current(lease, now_ms=now_ms):
            return False
        del self._leases[lease.request_id]
        return True

    def expire(self, *, now_ms: int) -> tuple[RequestLease, ...]:
        """Remove expired grants and report the requests needing cleanup."""
        self._advance(now_ms)
        expired = tuple(item for item in self._leases.values() if item.expires_at_ms <= now_ms)
        for lease in expired:
            del self._leases[lease.request_id]
        cleanup = (*self._superseded, *expired)
        self._superseded.clear()
        return cleanup

    def handoff(self, lease: RequestLease, owner: str, *, now_ms: int) -> RequestLease:
        """Replace the owner in a single coordinator turn without extending the deadline."""
        if not owner.strip() or owner == lease.owner:
            raise ValueError("a different owner is required")
        if not self.current(lease, now_ms=now_ms):
            raise ValueError("stale request lease")
        self._epoch += 1
        replacement = RequestLease(lease.request_id, owner, self._epoch, lease.expires_at_ms)
        self._leases[lease.request_id] = replacement
        return replacement
