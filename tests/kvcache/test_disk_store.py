"""A disk store counts the records left by the previous process."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from ayaka.kvcache.disk_store import DISK_KV_ALIGN_BYTES, DiskKVStore

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


def test_reopen_counts_existing_entries_and_preserves_recent_reads(tmp_path: Path) -> None:
    block = b"a" * 16
    state = b"b" * 16
    new = b"c" * 16
    budget = 2 * DISK_KV_ALIGN_BYTES
    initial = DiskKVStore(tmp_path, max_bytes=budget, min_free_bytes=0)
    assert initial.put_block(block, b"original")
    assert initial.put_state(state, b"state")
    reopened = DiskKVStore(tmp_path, max_bytes=budget, min_free_bytes=0)
    assert reopened.stats().used_bytes == budget
    assert reopened.get_block(block) == b"original"
    assert reopened.put_block(new, b"new")
    assert reopened.get_state(state) is None
    assert reopened.stats().evictions == 1
    assert reopened.get_block(block) == b"original"
    assert sum(path.stat().st_size for path in tmp_path.glob("*.ayk")) == budget


def test_lower_quota_and_unrelated_files_after_restart(tmp_path: Path) -> None:
    store = DiskKVStore(tmp_path, max_bytes=8192, min_free_bytes=0)
    assert store.put_block(b"a" * 16, b"first")
    assert store.put_state(b"a" * 16, b"second")
    unrelated = tmp_path / "notes.ayk"
    unrelated.write_bytes(b"untouched")
    reopened = DiskKVStore(tmp_path, max_bytes=4096, min_free_bytes=0)
    assert reopened.stats().num_entries == 1
    assert reopened.stats().used_bytes == 4096
    assert unrelated.read_bytes() == b"untouched"


def test_failed_replace_keeps_the_original(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    digest = b"a" * 16
    store = DiskKVStore(tmp_path, max_bytes=4096, min_free_bytes=0)
    assert store.put_block(digest, b"original")
    assert not store.put_block(digest, bytes(4096))

    def fail_replace(*args: object) -> None:
        raise OSError("publish failed")

    monkeypatch.setattr(type(tmp_path), "replace", fail_replace)
    with pytest.raises(OSError, match="publish failed"):
        store.put_block(digest, b"replacement")
    assert store.get_block(digest) == b"original"
    assert store.stats().used_bytes == 4096
    assert not list(tmp_path.glob("*.part"))


def test_truncated_file_is_a_cache_miss(tmp_path: Path) -> None:
    digest = b"c" * 16
    store = DiskKVStore(tmp_path, max_bytes=4096, min_free_bytes=0)
    assert store.put_block(digest, b"payload")
    [published] = list(tmp_path.glob("*.ayk"))
    published.write_bytes(b"bad")
    assert store.get_block(digest) is None
    assert store.stats().used_bytes == 0


@pytest.mark.parametrize("damage", ["version", "bit", "padding"])
def test_invalid_new_record_cannot_evict_valid_cache(tmp_path: Path, damage: str) -> None:
    store = DiskKVStore(tmp_path, max_bytes=16384, min_free_bytes=0)
    assert store.put_block(bytes(16), b"keep")
    assert store.put_state(bytes(16), b"discard")
    path = next(tmp_path.glob("gdn_*.ayk"))
    raw = bytearray(path.read_bytes())
    if damage == "padding":
        raw.extend(bytes(4096))
    elif damage == "bit":
        raw[24] ^= 1
    else:
        raw[10] = 1
    path.write_bytes(raw)
    reopened = DiskKVStore(tmp_path, max_bytes=8192 if damage == "padding" else 4096)
    assert reopened.get_state(bytes(16)) is None
    assert reopened.get_block(bytes(16)) == b"keep"
    assert reopened.stats().used_bytes == 4096


def test_payload_corruption_in_session_and_partial_write_recovery(tmp_path: Path) -> None:
    store = DiskKVStore(tmp_path, min_free_bytes=0)
    assert store.put_block(bytes(16), b"a")
    path = next(tmp_path.glob("*.ayk"))
    raw = bytearray(path.read_bytes())
    raw[24] ^= 1
    path.write_bytes(raw)
    assert store.get_block(bytes(16)) is None
    orphan = tmp_path / f".{path.stem}.{'b' * 32}.part"
    other = tmp_path / f".{path.stem}.other.part"
    orphan.write_bytes(bytes(4096))
    other.write_bytes(b"unrelated")
    DiskKVStore(tmp_path)
    assert not orphan.exists()
    assert other.read_bytes() == b"unrelated"


def test_exclusive_lock_ttl_fsync_and_prune(tmp_path: Path) -> None:
    import time

    first = DiskKVStore(tmp_path, max_bytes=16384, min_free_bytes=0, exclusive=True, fsync=True)
    try:
        assert first.put_block(b"1" * 16, b"durable")
        with pytest.raises((PermissionError, BlockingIOError)):
            DiskKVStore(tmp_path, max_bytes=16384, min_free_bytes=0, exclusive=True)
    finally:
        first.close()

    # Re-opening with exclusive=True succeeds once the previous owner released the lock.
    second = DiskKVStore(
        tmp_path,
        max_bytes=16384,
        min_free_bytes=0,
        exclusive=True,
        ttl_seconds=0.05,
        fsync=True,
    )
    try:
        assert second.get_block(b"1" * 16) == b"durable"
        assert second.put_block(b"2" * 16, b"ephemeral")
        time.sleep(0.08)
        assert second.get_block(b"2" * 16) is None
        assert second.prune_expired() >= 1
        assert second.stats().num_entries == 0
    finally:
        second.close()

    # Expired records left on disk are cleaned automatically on restart recovery.
    third = DiskKVStore(tmp_path, max_bytes=16384, min_free_bytes=0, exclusive=True)
    try:
        assert third.put_block(b"3" * 16, b"stale")
    finally:
        third.close()
    time.sleep(0.08)
    reopened = DiskKVStore(
        tmp_path, max_bytes=16384, min_free_bytes=0, exclusive=True, ttl_seconds=0.05
    )
    try:
        assert reopened.stats().num_entries == 0
        assert reopened.get_block(b"3" * 16) is None
    finally:
        reopened.close()
