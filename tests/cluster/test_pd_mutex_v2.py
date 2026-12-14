"""Tests for PR-18 PDMutex v2: batch RPCs, WAL epoch floor, WatchKey, and AsyncLeaseRenewer."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

import pytest

from ayaka.cluster.lease_renewer import AsyncLeaseRenewer
from ayaka.cluster.pd_mutex import LeaseHandle, LockScope
from ayaka.cluster.pd_mutex_service import (
    FileWalEpochFloor,
    GrpcPDMutexClient,
    LockEvent,
    LockEventKind,
    PDMutexCoordinatorServer,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.unit
def test_wal_epoch_floor_monotonic_across_coordinator_restarts(tmp_path: Path) -> None:
    wal = tmp_path / "epoch.wal"
    floor1 = FileWalEpochFloor(wal, block_size=50)
    assert floor1.next_safe_epoch == 1
    assert floor1.persisted_end == 50
    floor1.ensure_covered(55)
    assert floor1.persisted_end == 104

    # Simulated crash & restart: must strictly exceed previous persisted block end
    floor2 = FileWalEpochFloor(wal, block_size=50)
    assert floor2.next_safe_epoch == 105


@pytest.mark.unit
def test_grpc_pd_mutex_batch_atomic_watch_and_wal_restart(tmp_path: Path) -> None:
    pytest.importorskip("grpc")
    wal = tmp_path / "coord.wal"
    srv = PDMutexCoordinatorServer(bind_address="127.0.0.1:0", wal_path=wal, wal_block_size=100)
    addr = srv.start()
    client = GrpcPDMutexClient(addr)
    try:
        k1 = (LockScope.BLOCK_TRANSFER_PIN, "p0:g0:b1")
        k2 = (LockScope.BLOCK_TRANSFER_PIN, "p0:g0:b2")
        k3 = (LockScope.BLOCK_TRANSFER_PIN, "p0:g0:b3")

        # Hold k2 first -> atomic batch acquire must fail without leaking k1/k3
        held = client.acquire(k2, "other", ttl_ms=1000, now_ms=100)
        assert held.granted
        ok, replies = client.acquire_batch([k1, k2, k3], "p0", ttl_ms=1000, now_ms=110)
        assert not ok
        assert replies[1].current_owner == "other"
        assert client.active_leases == 1

        # Release k2 -> atomic batch acquire succeeds for all 3 in 1 RPC
        assert client.release(held.lease_id, "other", held.fence_epoch, now_ms=120).granted
        ok2, reps2 = client.acquire_batch([k1, k2, k3], "p0", ttl_ms=1000, now_ms=130)
        assert ok2
        assert client.active_leases == 3

        refs = [(r.lease_id, r.fence_epoch) for r in reps2]
        rok, _ = client.renew_batch(refs, "p0", ttl_ms=1000, now_ms=200)
        assert rok
        rel_ok, _ = client.release_batch(refs, "p0", now_ms=250)
        assert rel_ok
        assert client.active_leases == 0

        # Event-driven WatchKey for PrefixFlight follower (no polling!)
        pf_key = (LockScope.PREFIX_FLIGHT, "root:block0")
        leader = client.acquire(pf_key, "p0", ttl_ms=5000, now_ms=300)
        assert leader.granted

        received: list[LockEvent | None] = []

        def _follower() -> None:
            f_client = GrpcPDMutexClient(addr)
            try:
                received.append(f_client.watch_key(pf_key, timeout_ms=2000))
            finally:
                f_client.close()

        t = threading.Thread(target=_follower)
        t.start()
        time.sleep(0.05)
        t0 = time.perf_counter()
        client.release(leader.lease_id, "p0", leader.fence_epoch, now_ms=350)
        t.join(timeout=2.0)
        wakeup_ms = (time.perf_counter() - t0) * 1000
        assert received
        assert received[0] is not None
        assert received[0].kind is LockEventKind.RELEASED
        assert wakeup_ms < 500.0
        max_epoch_before_crash = client.current_fence_epoch
    finally:
        client.close()
        srv.stop()

    # Restart coordinator from same WAL -> new epoch MUST be strictly greater!
    srv2 = PDMutexCoordinatorServer(bind_address="127.0.0.1:0", wal_path=wal, wal_block_size=100)
    addr2 = srv2.start()
    c2 = GrpcPDMutexClient(addr2)
    try:
        r_after = c2.acquire((LockScope.REQUEST_HANDOFF, "req-after"), "p1", ttl_ms=500, now_ms=10)
        assert r_after.granted
        assert r_after.fence_epoch > max_epoch_before_crash
    finally:
        c2.close()
        srv2.stop()


@pytest.mark.unit
def test_async_lease_renewer_renews_and_self_fences_on_disconnect() -> None:
    pytest.importorskip("grpc")
    srv = PDMutexCoordinatorServer(bind_address="127.0.0.1:0")
    addr = srv.start()
    client = GrpcPDMutexClient(addr)
    fenced: list[LeaseHandle] = []
    now = [1000]
    renewer = AsyncLeaseRenewer(
        client,
        owner_id="p0",
        ttl_ms=200,
        safety_margin_ms=50,
        on_self_fence=fenced.append,
        clock_ms=lambda: now[0],
    )
    try:
        key = (LockScope.REQUEST_HANDOFF, "req-renew")
        rep = client.acquire(key, "p0", ttl_ms=200, now_ms=now[0])
        handle = rep.to_handle(key)
        assert handle is not None
        renewer.track(handle)

        # Advance time & renew: keeps lease alive
        now[0] = 1100
        renewer.tick_once()
        assert fenced == []
        assert client.verify_fence(key, "p0", handle.fence_epoch, now_ms=1250)

        # Simulate coordinator crash/partition + local deadline exceeded -> triggers self-fence!
        srv.stop()
        now[0] = 1280  # past local_deadline = 1300 - 50 = 1250
        renewer.tick_once()
        assert len(fenced) == 1
        assert fenced[0].lease_id == handle.lease_id
    finally:
        renewer.stop()
        client.close()
        srv.stop()
