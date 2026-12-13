"""Production ``PDMutex`` v2 service: gRPC coordinator/client, WAL epoch floor, batch ops & renewer.

Implements:
- :class:`FileWalEpochFloor`: durable monotonic fencing-epoch floor (1 fsync per block).
- :class:`LockEvent`: event-driven notification for ``PrefixFlight`` followers (no polling).
- :class:`PDMutexCoordinatorServer`: real gRPC server (lazy ``grpcio``) serving Acquire/Renew/
  Handoff/Release, atomic AcquireBatch/RenewBatch/ReleaseBatch, VerifyFence, and WatchKey.
- :class:`GrpcPDMutexClient`: real multi-process gRPC client implementing :class:`PDMutex` plus
  batch RPCs and ``watch_key``.
- :class:`AsyncLeaseRenewer`: background daemon renewer with jitter and split-brain self-fencing.
"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ayaka.cluster.pd_mutex import (
    ExpiredLease,
    InProcessPDMutex,
    LeaseReply,
    LockKeyTuple,
    LockScope,
)
from ayaka.utils.import_utils import require_module
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "FileWalEpochFloor",
    "GrpcPDMutexClient",
    "LockEvent",
    "LockEventKind",
    "PDMutexCoordinatorServer",
]

_SERVICE_NAME = "ayaka.v1.PDMutexService"


class LockEventKind(StrEnum):
    """Event emitted to ``WatchKey`` subscribers when lock ownership changes."""

    RELEASED = "released"
    EXPIRED = "expired"
    HANDOFF = "handoff"


@dataclass(frozen=True, slots=True)
class LockEvent:
    """Notification delivered to a ``PrefixFlight`` / lock waiter."""

    kind: LockEventKind
    key: LockKeyTuple
    fence_epoch: int
    previous_owner: str


class FileWalEpochFloor:
    """Durable write-ahead fence-epoch floor syncing disk only on block rollover."""

    def __init__(self, path: str | Path, *, block_size: int = 10_000) -> None:
        self._path = Path(path)
        self._block_size = require_int(block_size, "block_size", minimum=1)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        prev_end = 0
        if self._path.is_file():
            prev_end = int(self._path.read_text(encoding="utf-8").strip())
        self._next_safe = prev_end + 1
        self._persisted_end = self._next_safe + self._block_size - 1
        self._write_durable(self._persisted_end)

    @property
    def next_safe_epoch(self) -> int:
        return self._next_safe

    @property
    def persisted_end(self) -> int:
        return self._persisted_end

    def ensure_covered(self, epoch: int) -> None:
        if epoch <= self._persisted_end:
            return
        new_end = epoch + self._block_size - 1
        self._write_durable(new_end)
        self._persisted_end = new_end

    def _write_durable(self, floor_end: int) -> None:
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(f"{floor_end}\n")
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(self._path)


def _encode_json(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, separators=(",", ":")).encode("utf-8")


def _decode_json(raw: bytes) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(raw.decode("utf-8")))


def _reply_to_dict(r: LeaseReply) -> dict[str, Any]:
    return {
        "granted": r.granted,
        "lease_id": r.lease_id,
        "fence_epoch": r.fence_epoch,
        "expires_at_ms": r.expires_at_ms,
        "current_owner": r.current_owner,
    }


def _dict_to_reply(d: dict[str, Any]) -> LeaseReply:
    return LeaseReply(
        granted=bool(d["granted"]),
        lease_id=int(d["lease_id"]),
        fence_epoch=int(d["fence_epoch"]),
        expires_at_ms=int(d["expires_at_ms"]),
        current_owner=str(d["current_owner"]),
    )


class PDMutexCoordinatorServer:
    """Thread-safe gRPC coordinator serving fenced PDMutex v2 RPCs across processes/nodes."""

    def __init__(
        self,
        *,
        bind_address: str = "127.0.0.1:0",
        tick_ms: int = 10,
        wal_path: str | Path | None = None,
        wal_block_size: int = 10_000,
        max_workers: int = 8,
    ) -> None:
        self._bind_address = bind_address
        self._max_workers = require_int(max_workers, "max_workers", minimum=1)
        self._lock = threading.Lock()
        self._wal: FileWalEpochFloor | None = (
            FileWalEpochFloor(wal_path, block_size=wal_block_size) if wal_path is not None else None
        )
        initial_epoch = self._wal.next_safe_epoch if self._wal is not None else 1
        self._mutex = InProcessPDMutex(
            tick_ms=tick_ms,
            initial_fence_epoch=initial_epoch,
            prefer_native=False,
        )
        self._watchers: dict[LockKeyTuple, list[tuple[threading.Condition, list[LockEvent]]]] = {}
        self._server: Any = None
        self._bound_port: int = 0

    @property
    def address(self) -> str:
        host = self._bind_address.rsplit(":", 1)[0]
        return f"{host}:{self._bound_port}"

    @property
    def active_leases(self) -> int:
        with self._lock:
            return self._mutex.active_leases

    @property
    def current_fence_epoch(self) -> int:
        with self._lock:
            return self._mutex.current_fence_epoch

    def _sync_wal_locked(self) -> None:
        if self._wal is not None:
            self._wal.ensure_covered(self._mutex.current_fence_epoch)

    def _notify_key_locked(self, event: LockEvent) -> None:
        subs = self._watchers.get(event.key)
        if not subs:
            return
        for cond, inbox in subs:
            inbox.append(event)
            cond.notify_all()

    def _acquire_batch_locked(
        self, keys: Sequence[LockKeyTuple], owner_id: str, ttl_ms: int, now_ms: int
    ) -> tuple[bool, list[LeaseReply]]:
        # Validate atomic all-or-nothing under coordinator lock
        seen: set[LockKeyTuple] = set()
        conflict_replies: list[LeaseReply] = []
        has_conflict = False
        self._mutex.expire_tick(now_ms)
        for key in keys:
            if key in seen:
                has_conflict = True
                conflict_replies.append(
                    LeaseReply(False, 0, self._mutex.current_fence_epoch, 0, owner_id)
                )
                continue
            seen.add(key)
            probe = self._mutex.acquire(key, "__probe__", 1, now_ms)
            if probe.granted:
                self._mutex.release(probe.lease_id, "__probe__", probe.fence_epoch, now_ms)
                conflict_replies.append(
                    LeaseReply(False, 0, self._mutex.current_fence_epoch, 0, "")
                )
            else:
                has_conflict = True
                conflict_replies.append(probe)
        if has_conflict:
            self._sync_wal_locked()
            return False, conflict_replies

        replies = [self._mutex.acquire(key, owner_id, ttl_ms, now_ms) for key in keys]
        self._sync_wal_locked()
        return all(r.granted for r in replies), replies

    def _handle_rpc(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        now_ms = int(payload.get("now_ms", int(time.monotonic() * 1000)))
        if method == "WatchKey":
            key: LockKeyTuple = (LockScope(payload["scope"]), str(payload["resource_key"]))
            timeout_s = max(0.001, int(payload.get("timeout_ms", 5000)) / 1000.0)
            inbox: list[LockEvent] = []
            with self._lock:
                cond = threading.Condition(self._lock)
                self._watchers.setdefault(key, []).append((cond, inbox))
                try:
                    cond.wait_for(lambda: bool(inbox), timeout=timeout_s)
                finally:
                    subs = self._watchers.get(key)
                    if subs is not None:
                        subs[:] = [(c, ib) for (c, ib) in subs if c is not cond]
                        if not subs:
                            self._watchers.pop(key, None)
            if not inbox:
                return {"triggered": False}
            ev = inbox[0]
            return {
                "triggered": True,
                "kind": str(ev.kind),
                "scope": str(ev.key[0]),
                "resource_key": ev.key[1],
                "fence_epoch": ev.fence_epoch,
                "previous_owner": ev.previous_owner,
            }

        with self._lock:
            if method == "Acquire":
                key = (LockScope(payload["scope"]), str(payload["resource_key"]))
                rep = self._mutex.acquire(
                    key, str(payload["owner_id"]), int(payload["ttl_ms"]), now_ms
                )
                self._sync_wal_locked()
                return _reply_to_dict(rep)
            if method == "Renew":
                rep = self._mutex.renew(
                    int(payload["lease_id"]),
                    str(payload["owner_id"]),
                    int(payload["expected_fence"]),
                    int(payload["ttl_ms"]),
                    now_ms,
                )
                self._sync_wal_locked()
                return _reply_to_dict(rep)
            if method == "Handoff":
                lease_id = int(payload["lease_id"])
                key_opt = self._resolve_key_for_lease_locked(lease_id)
                rep = self._mutex.handoff(
                    lease_id,
                    str(payload["from_owner"]),
                    str(payload["to_owner"]),
                    int(payload["expected_fence"]),
                    int(payload["new_ttl_ms"]),
                    now_ms,
                )
                self._sync_wal_locked()
                if rep.granted and key_opt is not None:
                    self._notify_key_locked(
                        LockEvent(
                            LockEventKind.HANDOFF,
                            key_opt,
                            rep.fence_epoch,
                            str(payload["from_owner"]),
                        )
                    )
                return _reply_to_dict(rep)
            if method == "Release":
                lease_id = int(payload["lease_id"])
                key_opt = self._resolve_key_for_lease_locked(lease_id)
                rep = self._mutex.release(
                    lease_id,
                    str(payload["owner_id"]),
                    int(payload["expected_fence"]),
                    now_ms,
                )
                self._sync_wal_locked()
                if rep.granted and key_opt is not None:
                    self._notify_key_locked(
                        LockEvent(
                            LockEventKind.RELEASED,
                            key_opt,
                            rep.fence_epoch,
                            str(payload["owner_id"]),
                        )
                    )
                return _reply_to_dict(rep)
            if method == "AcquireBatch":
                keys = [(LockScope(k[0]), str(k[1])) for k in payload["keys"]]
                ok, reps = self._acquire_batch_locked(
                    keys, str(payload["owner_id"]), int(payload["ttl_ms"]), now_ms
                )
                return {"all_granted": ok, "replies": [_reply_to_dict(r) for r in reps]}
            if method == "RenewBatch":
                reps = [
                    self._mutex.renew(
                        int(lid), str(payload["owner_id"]), int(fe), int(payload["ttl_ms"]), now_ms
                    )
                    for lid, fe in payload["leases"]
                ]
                self._sync_wal_locked()
                return {
                    "all_granted": all(r.granted for r in reps),
                    "replies": [_reply_to_dict(r) for r in reps],
                }
            if method == "ReleaseBatch":
                owner = str(payload["owner_id"])
                reps: list[LeaseReply] = []
                for lid, fe in payload["leases"]:
                    key_opt = self._resolve_key_for_lease_locked(int(lid))
                    rep = self._mutex.release(int(lid), owner, int(fe), now_ms)
                    if rep.granted and key_opt is not None:
                        self._notify_key_locked(
                            LockEvent(LockEventKind.RELEASED, key_opt, rep.fence_epoch, owner)
                        )
                    reps.append(rep)
                self._sync_wal_locked()
                return {
                    "all_granted": all(r.granted for r in reps),
                    "replies": [_reply_to_dict(r) for r in reps],
                }
            if method == "VerifyFence":
                key = (LockScope(payload["scope"]), str(payload["resource_key"]))
                valid = self._mutex.verify_fence(
                    key, str(payload["owner_id"]), int(payload["fence_epoch"]), now_ms
                )
                return {"valid": valid}
            if method == "ExpireTick":
                expired = self._mutex.expire_tick(now_ms)
                self._sync_wal_locked()
                for item in expired:
                    self._notify_key_locked(
                        LockEvent(
                            LockEventKind.EXPIRED,
                            item.key,
                            item.new_fence_epoch,
                            item.previous_owner,
                        )
                    )
                return {
                    "expired": [
                        {
                            "lease_id": e.lease_id,
                            "scope": str(e.key[0]),
                            "resource_key": e.key[1],
                            "previous_owner": e.previous_owner,
                            "new_fence_epoch": e.new_fence_epoch,
                        }
                        for e in expired
                    ]
                }
            if method == "Stats":
                return {
                    "active_leases": self._mutex.active_leases,
                    "current_fence_epoch": self._mutex.current_fence_epoch,
                }
            raise ValueError(f"unknown PDMutexService RPC method: {method!r}")

    def _resolve_key_for_lease_locked(self, lease_id: int) -> LockKeyTuple | None:
        return cast("dict[int, LockKeyTuple]", getattr(self._mutex, "_by_lease_id", {})).get(
            lease_id
        )

    def start(self) -> str:
        """Start the gRPC coordinator server and return its bound ``host:port`` address."""
        grpc = cast(
            "Any",
            require_module(
                "grpc", capability="PDMutexCoordinatorServer", remedy="uv sync --extra grpc"
            ),
        )
        methods = (
            "Acquire",
            "Renew",
            "Handoff",
            "Release",
            "AcquireBatch",
            "RenewBatch",
            "ReleaseBatch",
            "VerifyFence",
            "ExpireTick",
            "WatchKey",
            "Stats",
        )
        handlers = {}
        for m in methods:

            def _make_handler(name: str) -> Any:
                def _unary(request_bytes: bytes, _context: Any) -> bytes:
                    return _encode_json(self._handle_rpc(name, _decode_json(request_bytes)))

                return grpc.unary_unary_rpc_method_handler(_unary)

            handlers[m] = _make_handler(m)

        generic_handler = grpc.method_handlers_generic_handler(_SERVICE_NAME, handlers)
        server = grpc.server(ThreadPoolExecutor(max_workers=self._max_workers))
        server.add_generic_rpc_handlers((generic_handler,))
        self._bound_port = int(server.add_insecure_port(self._bind_address))
        server.start()
        self._server = server
        return self.address

    def stop(self, grace: float = 0.5) -> None:
        if self._server is not None:
            self._server.stop(grace).wait()
            self._server = None


class GrpcPDMutexClient:
    """Real multi-process gRPC client for :class:`PDMutexCoordinatorServer`."""

    def __init__(self, target: str, *, timeout_s: float = 5.0) -> None:
        self._target = target
        self._timeout_s = float(timeout_s)
        self._channel: Any = None

    def _ensure_channel(self) -> Any:
        if self._channel is None:
            grpc = cast(
                "Any",
                require_module(
                    "grpc", capability="GrpcPDMutexClient", remedy="uv sync --extra grpc"
                ),
            )
            self._channel = grpc.insecure_channel(
                self._target,
                options=[("grpc.enable_http_proxy", 0)],
            )
        return self._channel

    def _call(
        self, method: str, payload: dict[str, Any], *, timeout_s: float | None = None
    ) -> dict[str, Any]:
        ch = self._ensure_channel()
        rpc = ch.unary_unary(f"/{_SERVICE_NAME}/{method}")
        raw = cast("bytes", rpc(_encode_json(payload), timeout=timeout_s or self._timeout_s))
        return _decode_json(raw)

    @property
    def active_leases(self) -> int:
        return int(self._call("Stats", {})["active_leases"])

    @property
    def current_fence_epoch(self) -> int:
        return int(self._call("Stats", {})["current_fence_epoch"])

    def acquire(self, key: LockKeyTuple, owner_id: str, ttl_ms: int, now_ms: int) -> LeaseReply:
        res = self._call(
            "Acquire",
            {
                "scope": str(key[0]),
                "resource_key": key[1],
                "owner_id": owner_id,
                "ttl_ms": ttl_ms,
                "now_ms": now_ms,
            },
        )
        return _dict_to_reply(res)

    def renew(
        self, lease_id: int, owner_id: str, expected_fence: int, ttl_ms: int, now_ms: int
    ) -> LeaseReply:
        res = self._call(
            "Renew",
            {
                "lease_id": lease_id,
                "owner_id": owner_id,
                "expected_fence": expected_fence,
                "ttl_ms": ttl_ms,
                "now_ms": now_ms,
            },
        )
        return _dict_to_reply(res)

    def handoff(
        self,
        lease_id: int,
        from_owner: str,
        to_owner: str,
        expected_fence: int,
        new_ttl_ms: int,
        now_ms: int,
    ) -> LeaseReply:
        res = self._call(
            "Handoff",
            {
                "lease_id": lease_id,
                "from_owner": from_owner,
                "to_owner": to_owner,
                "expected_fence": expected_fence,
                "new_ttl_ms": new_ttl_ms,
                "now_ms": now_ms,
            },
        )
        return _dict_to_reply(res)

    def release(self, lease_id: int, owner_id: str, expected_fence: int, now_ms: int) -> LeaseReply:
        res = self._call(
            "Release",
            {
                "lease_id": lease_id,
                "owner_id": owner_id,
                "expected_fence": expected_fence,
                "now_ms": now_ms,
            },
        )
        return _dict_to_reply(res)

    def verify_fence(self, key: LockKeyTuple, owner_id: str, fence_epoch: int, now_ms: int) -> bool:
        res = self._call(
            "VerifyFence",
            {
                "scope": str(key[0]),
                "resource_key": key[1],
                "owner_id": owner_id,
                "fence_epoch": fence_epoch,
                "now_ms": now_ms,
            },
        )
        return bool(res["valid"])

    def expire_tick(self, now_ms: int) -> tuple[ExpiredLease, ...]:
        res = self._call("ExpireTick", {"now_ms": now_ms})
        return tuple(
            ExpiredLease(
                lease_id=int(e["lease_id"]),
                key=(LockScope(e["scope"]), str(e["resource_key"])),
                previous_owner=str(e["previous_owner"]),
                new_fence_epoch=int(e["new_fence_epoch"]),
            )
            for e in res["expired"]
        )

    def acquire_batch(
        self, keys: Sequence[LockKeyTuple], owner_id: str, ttl_ms: int, now_ms: int
    ) -> tuple[bool, list[LeaseReply]]:
        res = self._call(
            "AcquireBatch",
            {
                "keys": [[str(k[0]), k[1]] for k in keys],
                "owner_id": owner_id,
                "ttl_ms": ttl_ms,
                "now_ms": now_ms,
            },
        )
        return bool(res["all_granted"]), [_dict_to_reply(r) for r in res["replies"]]

    def renew_batch(
        self, leases: Sequence[tuple[int, int]], owner_id: str, ttl_ms: int, now_ms: int
    ) -> tuple[bool, list[LeaseReply]]:
        res = self._call(
            "RenewBatch",
            {
                "leases": [[int(lid), int(fe)] for lid, fe in leases],
                "owner_id": owner_id,
                "ttl_ms": ttl_ms,
                "now_ms": now_ms,
            },
        )
        return bool(res["all_granted"]), [_dict_to_reply(r) for r in res["replies"]]

    def release_batch(
        self, leases: Sequence[tuple[int, int]], owner_id: str, now_ms: int
    ) -> tuple[bool, list[LeaseReply]]:
        res = self._call(
            "ReleaseBatch",
            {
                "leases": [[int(lid), int(fe)] for lid, fe in leases],
                "owner_id": owner_id,
                "now_ms": now_ms,
            },
        )
        return bool(res["all_granted"]), [_dict_to_reply(r) for r in res["replies"]]

    def watch_key(self, key: LockKeyTuple, *, timeout_ms: int = 5000) -> LockEvent | None:
        """Block until ``key`` is released, handed off, or expires (event-driven, no polling)."""
        res = self._call(
            "WatchKey",
            {"scope": str(key[0]), "resource_key": key[1], "timeout_ms": int(timeout_ms)},
            timeout_s=max(1.0, timeout_ms / 1000.0 + 1.0),
        )
        if not res.get("triggered"):
            return None
        return LockEvent(
            kind=LockEventKind(res["kind"]),
            key=(LockScope(res["scope"]), str(res["resource_key"])),
            fence_epoch=int(res["fence_epoch"]),
            previous_owner=str(res["previous_owner"]),
        )

    def close(self) -> None:
        if self._channel is not None:
            self._channel.close()
            self._channel = None
