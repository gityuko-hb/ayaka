"""Exercise the SSD store at real process boundaries with disposable data."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING

import pytest

from ayaka.kvcache import disk_store as disk_store_module
from ayaka.kvcache.disk_store import DISK_KV_ALIGN_BYTES, DiskKVStore

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

_CHILD = """
import os, sys
from pathlib import Path
from ayaka.kvcache.disk_store import DiskKVStore
directory, phase = sys.argv[1:]
store = DiskKVStore(directory, exclusive=True, fsync=True, use_native_direct_io=False)
real_sync, real_replace = os.fsync, Path.replace

def sync(fd):
    if phase == "before_flush":
        os._exit(73)
    real_sync(fd)
    if phase == "after_flush":
        os._exit(73)

def replace(path, target):
    real_replace(path, target)
    if phase == "after_replace":
        os._exit(73)
    return target

os.fsync = sync
Path.replace = replace
store.put_block(b"a"*16, b"new"*4096)
"""


@pytest.mark.parametrize("phase", ["before_flush", "after_flush", "after_replace"])
def test_writer_dies_during_replacement(tmp_path: Path, phase: str) -> None:
    original = DiskKVStore(tmp_path, exclusive=True, fsync=True)
    assert original.put_block(b"a" * 16, b"old")
    assert original.put_block(b"b" * 16, b"unrelated")
    original.close()
    child = subprocess.run(  # noqa: S603 - fixed fixture and interpreter, no shell
        [sys.executable, "-B", "-c", _CHILD, str(tmp_path), phase],
        timeout=45,
        capture_output=True,
        check=False,
    )
    assert child.returncode == 73, child.stderr
    recovered = DiskKVStore(tmp_path, exclusive=True)
    try:
        expected = b"new" * 4096 if phase == "after_replace" else b"old"
        assert recovered.get_block(b"a" * 16) == expected
        assert recovered.get_block(b"b" * 16) == b"unrelated"
        assert not list(tmp_path.glob("*.part"))
        assert recovered.stats().used_bytes == sum(p.stat().st_size for p in tmp_path.glob("*.ayk"))
    finally:
        recovered.close()


def test_quota_recovery_and_closed_owner(tmp_path: Path) -> None:
    a, b = b"a" * 16, b"b" * 16
    cap = 2 * DISK_KV_ALIGN_BYTES
    first = DiskKVStore(tmp_path, exclusive=True, max_tenant_bytes=cap)
    assert first.put_block(b, b"b", tenant=b)
    assert first.put_block(a, b"a", tenant=a)
    assert first.put_block(b"c" * 16, b"c", tenant=a)
    first.close()
    second = DiskKVStore(tmp_path, exclusive=True, max_tenant_bytes=cap)
    try:
        assert not first.put_block(b, b"invalid")
        assert not first.delete(b)
        first.clear()
        assert second.get_block(a) == b"a"
        assert second.put_block(b"d" * 16, b"d", tenant=a)
        assert second.get_block(b"c" * 16) is None
        assert second.get_block(a) == b"a"
        assert second.get_block(b) == b"b"
        assert not second.put_block(a, bytes(cap), tenant=a)
        assert second.get_block(a) == b"a"
        assert second.stats().used_bytes == 3 * DISK_KV_ALIGN_BYTES
        assert second.stats().evictions == 1
    finally:
        second.close()


def test_bad_quota_identity_fails_crc(tmp_path: Path) -> None:
    store = DiskKVStore(tmp_path, max_tenant_bytes=4096)
    assert store.put_block(b"x" * 16, b"original", tenant=b"a" * 16)
    store.close()
    path = next(tmp_path.glob("*.ayk"))
    raw = bytearray(path.read_bytes())
    raw[24] ^= 1
    path.write_bytes(raw)
    assert DiskKVStore(tmp_path, max_tenant_bytes=4096).stats().num_entries == 0


def test_expired_key_can_be_written_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = DiskKVStore(tmp_path, ttl_seconds=10)
    key = b"a" * 16
    assert store.put_block(key, b"old")
    later = time.time_ns() + 11_000_000_000
    monkeypatch.setattr(time, "time_ns", lambda: later)
    assert not store.contains_block(key)
    assert store.stats().used_bytes == 0
    monkeypatch.undo()
    assert store.put_block(key, b"new")
    assert store.get_block(key) == b"new"


def _sync_directories(monkeypatch: pytest.MonkeyPatch) -> None:
    """Take the path that flushes the directory, also on Windows, where it cannot be opened."""
    monkeypatch.setattr(disk_store_module, "_SYNCS_DIRECTORY", True)


def test_dir_fsync_runs_outside_lock_before_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = DiskKVStore(tmp_path, max_bytes=16384, min_free_bytes=0, fsync=True)
    _sync_directories(monkeypatch)
    real_fsync = os.fsync
    observed: list[tuple[bool, int]] = []

    def spy() -> None:
        # Both must run unlocked and before _index().
        acquired_by_peer = False

        def probe() -> None:
            nonlocal acquired_by_peer
            if store._lock.acquire(blocking=False):
                acquired_by_peer = True
                store._lock.release()

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join(timeout=2)
        observed.append((acquired_by_peer, store.stats().num_entries))

    def sync_file(fd: int) -> None:
        spy()
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", sync_file)
    monkeypatch.setattr(disk_store_module, "_sync_directory", lambda _root: spy())
    assert store.put_block(b"f" * 16, b"durable")
    # Two flushes: the file (before the lock) and the directory (after replace, before _index).
    assert len(observed) == 2
    assert all(lock_free and num_entries == 0 for lock_free, num_entries in observed)
    assert store.stats().num_entries == 1
    assert store.get_block(b"f" * 16) == b"durable"


def test_per_tenant_ordered_dict_eviction_and_accounting(tmp_path: Path) -> None:
    tenant_a = b"a" * 16
    tenant_b = b"b" * 16
    cap = 2 * DISK_KV_ALIGN_BYTES
    store = DiskKVStore(
        tmp_path,
        max_bytes=10 * DISK_KV_ALIGN_BYTES,
        min_free_bytes=0,
        max_tenant_bytes=cap,
    )
    a_keys = [bytes([i]) * 16 for i in range(1, 5)]
    b_keys = [bytes([10 + i]) * 16 for i in range(1, 5)]

    # Fill tenant A up to cap, then tenant B up to cap.
    assert store.put_block(a_keys[0], b"a0", tenant=tenant_a)
    assert store.put_block(a_keys[1], b"a1", tenant=tenant_a)
    assert store.put_block(b_keys[0], b"b0", tenant=tenant_b)
    assert store.put_block(b_keys[1], b"b1", tenant=tenant_b)

    # Touch b_keys[0] so b_keys[1] becomes tenant B's LRU victim.
    assert store.get_block(b_keys[0]) == b"b0"
    assert store.put_block(b_keys[2], b"b2", tenant=tenant_b)
    assert store.get_block(b_keys[1]) is None
    assert store.get_block(b_keys[0]) == b"b0"
    assert store.get_block(b_keys[2]) == b"b2"
    # Tenant A's entries must be untouched.
    assert store.get_block(a_keys[0]) == b"a0"
    assert store.get_block(a_keys[1]) == b"a1"

    # Overwriting an existing key under a new tenant updates both tenant buckets accurately.
    assert store.put_block(a_keys[0], b"moved-to-b", tenant=tenant_b)
    assert store.get_block(b_keys[0]) is None
    assert store.get_block(a_keys[0]) == b"moved-to-b"
    assert store._tenant_usage == {
        tenant_a: DISK_KV_ALIGN_BYTES,
        tenant_b: 2 * DISK_KV_ALIGN_BYTES,
    }
    assert store.stats().used_bytes == 3 * DISK_KV_ALIGN_BYTES
    assert store.stats().used_bytes == sum(p.stat().st_size for p in tmp_path.glob("*.ayk"))

    # Deleting all entries for a tenant cleans up its per-tenant OrderedDict cleanly.
    assert store.delete(a_keys[1])
    assert tenant_a not in store._tenant_lrus
    assert tenant_a not in store._tenant_usage
    assert store.stats().used_bytes == 2 * DISK_KV_ALIGN_BYTES


def test_unlocked_dir_fsync_races_with_clear_prune_trim_and_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _sync_directories(monkeypatch)

    def sync_at_once(_root: Path) -> None:
        pass

    # 1. clear() during unlocked dir fsync discards the in-flight put_block.
    store1 = DiskKVStore(tmp_path / "clear_race", max_bytes=16384, min_free_bytes=0, fsync=True)
    entered_dir_sync = threading.Event()
    release_dir_sync = threading.Event()

    def pause_first_dir_sync(_root: Path) -> None:
        if not entered_dir_sync.is_set():
            entered_dir_sync.set()
            assert release_dir_sync.wait(timeout=5)

    monkeypatch.setattr(disk_store_module, "_sync_directory", pause_first_dir_sync)
    k1 = b"1" * 16
    results: list[bool] = []
    t1 = threading.Thread(target=lambda: results.append(store1.put_block(k1, b"v1")))
    t1.start()
    assert entered_dir_sync.wait(timeout=5)
    store1.clear()
    release_dir_sync.set()
    t1.join(timeout=5)
    assert results == [False]
    assert store1.stats().num_entries == 0
    assert store1.stats().used_bytes == 0
    assert not store1.contains_block(k1)
    assert store1.get_block(k1) is None
    assert not list((tmp_path / "clear_race").glob("*.ayk"))

    # 2. prune_expired() and contains_block() during unlocked dir fsync do not unlink the new file.
    real_time_ns = time.time_ns
    now = real_time_ns()
    monkeypatch.setattr(time, "time_ns", lambda: now)
    monkeypatch.setattr(disk_store_module, "_sync_directory", sync_at_once)
    store2 = DiskKVStore(
        tmp_path / "prune_race", max_bytes=16384, min_free_bytes=0, ttl_seconds=10.0, fsync=True
    )
    assert store2.put_block(k1, b"stale")
    monkeypatch.setattr(time, "time_ns", lambda: now + 20_000_000_000)
    entered_dir_sync.clear()
    release_dir_sync.clear()
    monkeypatch.setattr(disk_store_module, "_sync_directory", pause_first_dir_sync)
    results.clear()
    t2 = threading.Thread(target=lambda: results.append(store2.put_block(k1, b"fresh")))
    t2.start()
    assert entered_dir_sync.wait(timeout=5)
    assert not store2.contains_block(k1)
    assert store2.prune_expired() == 0
    release_dir_sync.set()
    t2.join(timeout=5)
    monkeypatch.setattr(time, "time_ns", real_time_ns)
    assert results == [True]
    assert store2.get_block(k1) == b"fresh"
    assert store2.stats().used_bytes == DISK_KV_ALIGN_BYTES

    # 3. _trim() during unlocked dir fsync skips the publishing key and evicts another entry.
    monkeypatch.setattr(disk_store_module, "_sync_directory", sync_at_once)
    store3 = DiskKVStore(
        tmp_path / "trim_race",
        max_bytes=2 * DISK_KV_ALIGN_BYTES,
        min_free_bytes=0,
        fsync=True,
    )
    k2, k3 = b"2" * 16, b"3" * 16
    assert store3.put_block(k1, b"k1-old")
    assert store3.put_block(k2, b"k2")
    entered_dir_sync.clear()
    release_dir_sync.clear()
    monkeypatch.setattr(disk_store_module, "_sync_directory", pause_first_dir_sync)
    results.clear()
    t3 = threading.Thread(target=lambda: results.append(store3.put_block(k1, b"k1-new")))
    t3.start()
    assert entered_dir_sync.wait(timeout=5)
    # Main thread's put_block(k3) completes without pausing (entered_dir_sync already set)
    # and triggers _trim while k1 is in _publishing.
    assert store3.put_block(k3, b"k3")
    release_dir_sync.set()
    t3.join(timeout=5)
    assert results == [True]
    assert store3.get_block(k1) == b"k1-new"
    assert store3.get_block(k2) is None
    assert store3.get_block(k3) == b"k3"
    assert store3.stats().used_bytes == 2 * DISK_KV_ALIGN_BYTES

    # 4. Concurrent overwrite during unlocked dir fsync does not let stale size/stamp win.
    monkeypatch.setattr(disk_store_module, "_sync_directory", sync_at_once)
    store4 = DiskKVStore(tmp_path / "overwrite_race", max_bytes=32768, min_free_bytes=0, fsync=True)
    entered_dir_sync.clear()
    release_dir_sync.clear()
    monkeypatch.setattr(disk_store_module, "_sync_directory", pause_first_dir_sync)
    results.clear()
    t4 = threading.Thread(target=lambda: results.append(store4.put_block(k1, b"first")))
    t4.start()
    assert entered_dir_sync.wait(timeout=5)
    bigger = b"second-" + b"x" * 5000
    assert store4.put_block(k1, bigger)
    release_dir_sync.set()
    t4.join(timeout=5)
    assert results == [False]
    assert store4.get_block(k1) == bigger
    assert store4.stats().used_bytes == sum(
        p.stat().st_size for p in (tmp_path / "overwrite_race").glob("*.ayk")
    )
