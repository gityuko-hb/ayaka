"""Unit tests for SealKV Tiered GroupDirectory (atomic publish, anti-ABA, WAR, prefix sharing)."""

from __future__ import annotations

import pytest

from ayaka.core.errors import CapacityError, EngineError
from ayaka.kvcache.sealkv_groups import GroupDirectory, GroupState

pytestmark = pytest.mark.unit


class _FakeEvent:
    def __init__(self, done: bool = False) -> None:
        self.done = done

    def query(self) -> bool:
        return self.done


def test_atomic_publish_and_abort_rollback() -> None:
    d = GroupDirectory(capacity_slots=5)  # 4 usable slots (1..4)
    assert d.free_count == 4

    entry, reused = d.begin_seal("r1", 0, token_start=128, token_count=128)
    assert not reused
    assert entry.state is GroupState.SEALING
    # Unpublished group is invisible to readers!
    assert d.live_groups("r1") == ()

    # Rollback frees the slot immediately
    d.abort_seal(entry)
    assert d.free_count == 4
    d.check_integrity()

    # Publish makes it live
    e2, _ = d.begin_seal("r1", 0, token_start=128, token_count=128)
    assert e2.version > entry.version
    d.commit_publish("r1", 0, e2)
    assert [g.slot for g in d.live_groups("r1")] == [e2.slot]
    assert d.free_count == 3
    d.check_integrity()


def test_anti_aba_version_rejects_stale_reader() -> None:
    d = GroupDirectory(capacity_slots=3)  # 2 usable slots
    e1, _ = d.begin_seal("r1", 0, token_start=128, token_count=128)
    d.commit_publish("r1", 0, e1)
    old_slot, old_ver = e1.slot, e1.version

    d.release_request("r1")
    assert d.free_count == 2

    # Reallocate same physical slot for a different request
    e2, _ = d.begin_seal("r2", 0, token_start=128, token_count=128)
    e3, _ = d.begin_seal("r2", 1, token_start=256, token_count=128)
    d.commit_publish("r2", 0, e2)
    d.commit_publish("r2", 1, e3)
    target = e2 if e2.slot == old_slot else e3
    assert target.slot == old_slot
    assert target.version != old_ver

    with pytest.raises(EngineError, match="stale cold group handle"):
        d.pin_for_read(old_slot, old_ver)
    # Valid new version pins cleanly
    pinned = d.pin_for_read(target.slot, target.version)
    assert pinned.state is GroupState.STAGING
    d.unpin_after_read(target.slot)
    d.check_integrity()


def test_war_deferred_release_waits_for_fwd_id_and_cuda_event() -> None:
    d = GroupDirectory(capacity_slots=2)  # 1 usable slot
    e, _ = d.begin_seal("r1", 0, token_start=128, token_count=128)
    d.commit_publish("r1", 0, e)

    ev = _FakeEvent(done=False)
    d.pin_for_read(e.slot, e.version)
    d.release_request("r1", fwd_id=7)
    # Still pinned + fwd_id=7 pending -> cannot allocate!
    with pytest.raises(CapacityError):
        d.begin_seal("r2", 0, token_start=128, token_count=128)

    d.unpin_after_read(e.slot, event=ev)
    assert d.free_count == 0
    # Step retires, but CUDA event is still in flight -> still held!
    assert d.on_step_processed(7) == 0
    assert d.free_count == 0
    # CUDA event completes -> slot reclaimed cleanly!
    ev.done = True
    assert d.reap_retired() == 1
    assert d.free_count == 1
    d.check_integrity()


def test_shared_prefix_groups_refcount_and_deduplicate() -> None:
    d = GroupDirectory(capacity_slots=4)
    digest = b"\xab" * 16
    e1, reused1 = d.begin_seal("r1", 0, token_start=128, token_count=128, prefix_digest=digest)
    assert not reused1
    d.commit_publish("r1", 0, e1)

    e2, reused2 = d.begin_seal("r2", 0, token_start=128, token_count=128, prefix_digest=digest)
    assert reused2
    assert e2.slot == e1.slot
    assert d.stats().shared_prefix_slots == 1
    assert d.stats().prefix_hits == 1

    # Releasing r1 keeps slot live for r2!
    assert d.release_request("r1") == 0
    assert d.live_groups("r2")[0].slot == e1.slot
    # Releasing r2 reclaims the slot
    assert d.release_request("r2") == 1
    assert d.free_count == 3
    d.check_integrity()
