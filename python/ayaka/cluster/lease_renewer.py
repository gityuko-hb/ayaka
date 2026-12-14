"""Background lease heartbeat renewer with jitter and split-brain self-fencing watchdog."""

from __future__ import annotations

import random
import threading
import time
from typing import TYPE_CHECKING

from ayaka.cluster.pd_mutex import LeaseHandle
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable

    from ayaka.cluster.pd_mutex_service import GrpcPDMutexClient

__all__ = ["AsyncLeaseRenewer"]


class AsyncLeaseRenewer:
    """Background daemon heartbeat renewing tracked leases with jitter and self-fencing watchdog."""

    def __init__(
        self,
        client: GrpcPDMutexClient,
        *,
        owner_id: str,
        ttl_ms: int = 500,
        safety_margin_ms: int = 80,
        on_self_fence: Callable[[LeaseHandle], None] | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._client = client
        self._owner_id = owner_id
        self._ttl_ms = require_int(ttl_ms, "ttl_ms", minimum=20)
        self._safety_margin_ms = require_int(safety_margin_ms, "safety_margin_ms", minimum=1)
        self._on_self_fence = on_self_fence
        self._clock_ms = clock_ms or (lambda: int(time.monotonic() * 1000))
        self._lock = threading.Lock()
        self._tracked: dict[int, LeaseHandle] = {}
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None

    def track(self, handle: LeaseHandle) -> None:
        with self._lock:
            self._tracked[handle.lease_id] = handle

    def untrack(self, lease_id: int) -> None:
        with self._lock:
            self._tracked.pop(lease_id, None)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run, name="ayaka-lease-renewer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self) -> None:
        rng = random.Random(0xA7A4A)  # noqa: S311
        while not self._stop_ev.is_set():
            base_s = max(0.01, (self._ttl_ms * 0.4) / 1000.0)
            jitter = rng.uniform(-0.1, 0.1) * base_s
            if self._stop_ev.wait(timeout=max(0.005, base_s + jitter)):
                break
            self.tick_once()

    def tick_once(self) -> None:
        """Renew all tracked leases in one batch RPC and self-fence any that fail or expire."""
        with self._lock:
            items = list(self._tracked.values())
        if not items:
            return
        now = self._clock_ms()
        refs = [(h.lease_id, h.fence_epoch) for h in items]
        fenced: list[LeaseHandle] = []
        try:
            _ok, replies = self._client.renew_batch(refs, self._owner_id, self._ttl_ms, now)
        except Exception:
            for h in items:
                if not h.is_locally_valid(now, self._safety_margin_ms):
                    fenced.append(h)
        else:
            with self._lock:
                for h, rep in zip(items, replies, strict=True):
                    if rep.granted and h.lease_id in self._tracked:
                        self._tracked[h.lease_id] = LeaseHandle(
                            lease_id=h.lease_id,
                            key=h.key,
                            owner_id=h.owner_id,
                            fence_epoch=rep.fence_epoch,
                            expires_at_ms=rep.expires_at_ms,
                        )
                    elif h.lease_id in self._tracked:
                        fenced.append(h)
        if fenced:
            with self._lock:
                for h in fenced:
                    self._tracked.pop(h.lease_id, None)
            if self._on_self_fence is not None:
                for h in fenced:
                    self._on_self_fence(h)
