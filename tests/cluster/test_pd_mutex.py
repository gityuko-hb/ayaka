"""Fault-injection and zero-cost layering tests for :mod:`ayaka.cluster.pd_mutex`.

Covers the 5 required distributed failure scenarios from ``docs/AYAKA_CORE_V2_PLAN.md`` Section 7.2:
1. Stale ``fence_epoch`` rejected after GC pause / handoff.
2. ``BlockTransferPin`` blocks LRU eviction while transferring.
3. ``PrefixFlight`` prevents thundering herd across concurrent P-nodes.
4. TTL expiration after worker crash automatically unpins blocks (``pinned_count == 0``).
5. Split-brain self-fencing halts local reads/writes before coordinator TTL expires.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from ayaka.cluster.pd_mutex import (
    ExpiredLease,
    FencedTransferGuard,
    GrpcPDMutex,
    InProcessPDMutex,
    LeaseHandle,
    LeaseReply,
    LockScope,
)
from ayaka.kvcache.blocks import BlockPool

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_built_native_lib() -> Path | None:
    target_dir = _REPO_ROOT / "rust" / "target"
    for rel in (
        "release/ayaka_native.dll",
        "release/libayaka_native.so",
        "release/libayaka_native.dylib",
        "debug/ayaka_native.dll",
        "debug/libayaka_native.so",
        "debug/libayaka_native.dylib",
    ):
        path = target_dir / rel
        if path.is_file():
            return path
    return None


@pytest.fixture
def loaded_ayaka_native(tmp_path: Path) -> Iterator[bool]:
    if "ayaka_native" in sys.modules:
        yield True
        return
    lib = _find_built_native_lib()
    if lib is None:
        yield False
        return
    suffix = ".pyd" if sys.platform == "win32" else ".so"
    staged = tmp_path / f"ayaka_native{suffix}"
    shutil.copy2(lib, staged)
    spec = importlib.util.spec_from_file_location("ayaka_native", staged)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["ayaka_native"] = module
    try:
        spec.loader.exec_module(module)
        yield True
    finally:
        sys.modules.pop("ayaka_native", None)


def test_fault_1_stale_fence_epoch_rejected_after_handoff_and_gc_pause() -> None:
    """Late writes from a paused P-node carrying old ``fence_epoch`` are rejected immediately."""
    mutex = InProcessPDMutex(tick_ms=10, initial_fence_epoch=1)
    key = (LockScope.REQUEST_HANDOFF, "req-gc-pause")

    r_p = mutex.acquire(key, "p-node-0", ttl_ms=100, now_ms=1000)
    assert r_p.granted
    assert r_p.fence_epoch == 1

    # Handoff P -> D bumps fence_epoch to 2.
    r_d = mutex.handoff(
        r_p.lease_id,
        from_owner="p-node-0",
        to_owner="d-node-0",
        expected_fence=r_p.fence_epoch,
        new_ttl_ms=100,
        now_ms=1020,
    )
    assert r_d.granted
    assert r_d.fence_epoch == 2

    # P-node wakes from GC pause with stale epoch 1 -> verify_fence, renew, and release all fail.
    assert not mutex.verify_fence(key, "p-node-0", r_p.fence_epoch, now_ms=1025)
    stale_renew = mutex.renew(r_p.lease_id, "p-node-0", r_p.fence_epoch, ttl_ms=100, now_ms=1025)
    assert not stale_renew.granted
    stale_release = mutex.release(r_p.lease_id, "p-node-0", r_p.fence_epoch, now_ms=1025)
    assert not stale_release.granted

    # D-node with epoch 2 remains valid and can cleanly release.
    assert mutex.verify_fence(key, "d-node-0", r_d.fence_epoch, now_ms=1025)
    assert mutex.release(r_d.lease_id, "d-node-0", r_d.fence_epoch, now_ms=1030).granted
    assert mutex.active_leases == 0


def test_fault_2_block_transfer_pin_blocks_lru_eviction() -> None:
    """``BlockTransferPin`` pins blocks in :class:`BlockPool` so LRU eviction skips them."""
    pool = BlockPool(5)  # usable blocks: 1, 2, 3, 4
    b1 = pool.allocate()
    b2 = pool.allocate()
    assert pool.register(b1, b"\x01" * 16)
    assert pool.register(b2, b"\x02" * 16)
    pool.free_chain([b1, b2])  # free queue: [3, 4, 2, 1]

    mutex = InProcessPDMutex(tick_ms=10)
    guard = FencedTransferGuard(mutex, pool, node_id="p0", group_idx=0, renew_margin_ms=20)
    handle = guard.pin_for_transfer(b2, owner_id="d0", ttl_ms=200, now_ms=100)
    assert handle is not None
    assert pool.pinned_count == 1
    assert pool.is_pinned(b2)

    # Allocate all remaining 3 free blocks -> b2 is protected and never evicted.
    allocated = [pool.allocate(), pool.allocate(), pool.allocate()]
    assert b2 not in allocated
    assert pool.lookup(b"\x02" * 16) == b2
    assert pool.free_count == 0
    pool.check_integrity()

    # Release transfer pin -> b2 returns to free queue as cached, pinned_count == 0.
    assert guard.release_pin(handle, now_ms=150)
    assert pool.pinned_count == 0
    assert pool.free_count == 1
    assert pool.cached_count == 1
    pool.check_integrity()


def test_fault_3_prefix_flight_prevents_thundering_herd() -> None:
    """Only one P-node acquires ``PrefixFlight`` for a cold prefix; followers wait and reuse."""
    mutex = InProcessPDMutex(tick_ms=10)
    key = (LockScope.PREFIX_FLIGHT, "root01:blk0")

    workers = [f"p-node-{i}" for i in range(6)]
    replies = [mutex.acquire(key, w, ttl_ms=500, now_ms=1000) for w in workers]
    winners = [w for w, r in zip(workers, replies, strict=True) if r.granted]
    followers = [r for r in replies if not r.granted]

    assert winners == ["p-node-0"]
    assert len(followers) == 5
    assert all(r.current_owner == "p-node-0" for r in followers)

    # Leader completes prefill & publishes prefix, then releases PrefixFlight.
    leader_reply = replies[0]
    assert mutex.release(
        leader_reply.lease_id, "p-node-0", leader_reply.fence_epoch, now_ms=1120
    ).granted
    assert mutex.active_leases == 0


def test_fault_4_ttl_expiry_on_worker_crash_unpins_blocks() -> None:
    """When a worker crashes mid-transfer without calling ``release()``, TTL expiry unpins VRAM."""
    pool = BlockPool(4)
    b1 = pool.allocate()
    assert pool.register(b1, b"\xaa" * 16)
    pool.free(b1)

    guard_holder: list[FencedTransferGuard] = []

    def _on_expire(ev: ExpiredLease) -> None:
        if guard_holder:
            guard_holder[0].handle_expired((ev,))

    mutex = InProcessPDMutex(tick_ms=10, on_expire=_on_expire)
    guard = FencedTransferGuard(mutex, pool, node_id="p0", group_idx=0)
    guard_holder.append(guard)

    handle = guard.pin_for_transfer(b1, owner_id="crashed-d-node", ttl_ms=50, now_ms=200)
    assert handle is not None
    assert pool.pinned_count == 1

    # Worker crashes; coordinator advances timing wheel past TTL.
    assert mutex.expire_tick(240) == ()
    assert pool.pinned_count == 1

    expired = mutex.expire_tick(260)
    assert len(expired) == 1
    assert expired[0].previous_owner == "crashed-d-node"
    assert expired[0].new_fence_epoch > handle.fence_epoch
    assert pool.pinned_count == 0
    assert pool.free_count == 3
    pool.check_integrity()


def test_fault_5_split_brain_self_fencing_halts_worker_before_ttl() -> None:
    """Under a network partition where ``renew()`` fails, worker self-fences before TTL elapses."""

    class _PartitionedTransport:
        def __init__(self, inner: InProcessPDMutex) -> None:
            self._inner = inner
            self.partitioned = False

        @property
        def active_leases(self) -> int:
            return self._inner.active_leases

        def acquire(
            self, key: tuple[LockScope, str], owner_id: str, ttl_ms: int, now_ms: int
        ) -> LeaseReply:
            return self._inner.acquire(key, owner_id, ttl_ms, now_ms)

        def renew(
            self, lease_id: int, owner_id: str, expected_fence: int, ttl_ms: int, now_ms: int
        ) -> LeaseReply:
            if self.partitioned:
                raise ConnectionError("coordinator unreachable (split-brain)")
            return self._inner.renew(lease_id, owner_id, expected_fence, ttl_ms, now_ms)

        def handoff(
            self,
            lease_id: int,
            from_owner: str,
            to_owner: str,
            expected_fence: int,
            new_ttl_ms: int,
            now_ms: int,
        ) -> LeaseReply:
            return self._inner.handoff(
                lease_id, from_owner, to_owner, expected_fence, new_ttl_ms, now_ms
            )

        def release(
            self, lease_id: int, owner_id: str, expected_fence: int, now_ms: int
        ) -> LeaseReply:
            return self._inner.release(lease_id, owner_id, expected_fence, now_ms)

        def verify_fence(
            self, key: tuple[LockScope, str], owner_id: str, fence_epoch: int, now_ms: int
        ) -> bool:
            return self._inner.verify_fence(key, owner_id, fence_epoch, now_ms)

        def expire_tick(self, now_ms: int) -> tuple[ExpiredLease, ...]:
            return self._inner.expire_tick(now_ms)

    backing = InProcessPDMutex(tick_ms=10)
    transport = _PartitionedTransport(backing)
    client = GrpcPDMutex("127.0.0.1:50051", renew_margin_ms=50, transport=transport)
    pool = BlockPool(4)
    b1 = pool.allocate()
    assert pool.register(b1, b"\xbb" * 16)
    pool.free(b1)

    guard = FencedTransferGuard(client, pool, node_id="p0", group_idx=0, renew_margin_ms=50)
    handle = guard.pin_for_transfer(b1, owner_id="p0", ttl_ms=200, now_ms=1000)
    assert isinstance(handle, LeaseHandle)
    assert handle.expires_at_ms == 1200

    # Network partitions at t=1140: renew fails, worker is still inside margin until 1150.
    transport.partitioned = True
    with pytest.raises(ConnectionError):
        client.renew(handle.lease_id, "p0", handle.fence_epoch, ttl_ms=200, now_ms=1140)
    assert guard.assert_writable(handle, now_ms=1140)

    # At t=1150 (= expires_at_ms - renew_margin_ms), worker self-fences BEFORE TTL (1200)!
    assert not handle.is_locally_valid(now_ms=1150, renew_margin_ms=50)
    assert not guard.assert_writable(handle, now_ms=1150)

    # Cleanup
    assert guard.release_pin(handle, now_ms=1155)
    assert pool.pinned_count == 0


def test_zero_cost_layering_import_ayaka_does_not_load_cluster_or_grpc() -> None:
    """``import ayaka`` must never eagerly import ``ayaka.cluster``, ``grpc``, or ``torch``."""
    code = (
        "import sys, ayaka\n"
        "loaded = [m for m in ('ayaka.cluster', 'grpc', 'google.protobuf', 'torch') "
        "if m in sys.modules]\n"
        "assert loaded == [], f'unexpected eager imports: {loaded}'\n"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr


def test_native_rust_pd_mutex_parity(loaded_ayaka_native: bool) -> None:
    """Rust ``NativePdMutex`` matches pure-Python ``InProcessPDMutex`` across lifecycle & expiry."""
    if not loaded_ayaka_native:
        pytest.skip("ayaka_native Rust extension not built in rust/target")

    py_m = InProcessPDMutex(tick_ms=10, initial_fence_epoch=5, prefer_native=False)
    rs_m = InProcessPDMutex(tick_ms=10, initial_fence_epoch=5, prefer_native=True)
    assert not py_m.is_native
    assert rs_m.is_native

    key = (LockScope.REQUEST_HANDOFF, "req-parity")
    r_py = py_m.acquire(key, "p0", 100, 500)
    r_rs = rs_m.acquire(key, "p0", 100, 500)
    assert r_py == r_rs

    h_py = py_m.handoff(r_py.lease_id, "p0", "d0", r_py.fence_epoch, 80, 520)
    h_rs = rs_m.handoff(r_rs.lease_id, "p0", "d0", r_rs.fence_epoch, 80, 520)
    assert h_py == h_rs
    assert py_m.verify_fence(key, "p0", r_py.fence_epoch, 530) is False
    assert rs_m.verify_fence(key, "p0", r_rs.fence_epoch, 530) is False
    assert py_m.verify_fence(key, "d0", h_py.fence_epoch, 530) is True
    assert rs_m.verify_fence(key, "d0", h_rs.fence_epoch, 530) is True

    exp_py = py_m.expire_tick(650)
    exp_rs = rs_m.expire_tick(650)
    assert exp_py == exp_rs
    assert len(exp_rs) == 1
    assert py_m.active_leases == rs_m.active_leases == 0
