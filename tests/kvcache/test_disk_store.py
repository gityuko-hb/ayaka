"""A disk store counts the records left by the previous process."""

from __future__ import annotations

from pathlib import Path

import pytest

import ayaka.kvcache.disk_store as disk_store_module
from ayaka.core.errors import ConfigError
from ayaka.kvcache.disk_store import DISK_KV_ALIGN_BYTES, DiskKVStore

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


def test_start_up_reads_headers_not_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = DiskKVStore(tmp_path, max_bytes=2**20, min_free_bytes=0, max_tenant_bytes=2**20)
    assert first.put_block(b"1" * 16, bytes(100_000), tenant=b"a" * 16)
    assert first.put_block(b"2" * 16, bytes(100_000))
    first.close()
    checked: list[Path] = []
    intact = disk_store_module._payload_intact

    def spy(path: Path) -> bool:
        checked.append(path)
        return intact(path)

    monkeypatch.setattr(disk_store_module, "_payload_intact", spy)
    second = DiskKVStore(tmp_path, max_bytes=2**20, min_free_bytes=0, max_tenant_bytes=2**20)
    assert second.stats().num_entries == 2
    assert checked == []
    assert second.get_block(b"1" * 16) == bytes(100_000)
    second.close()

    # Room for one: which one stays must not depend on a damaged record.
    DiskKVStore(tmp_path, max_bytes=110_592, min_free_bytes=0)
    assert len(checked) == 2


def test_exclusive_lock_ttl_fsync_and_prune(tmp_path: Path) -> None:
    import time

    first = DiskKVStore(tmp_path, max_bytes=16384, min_free_bytes=0, exclusive=True, fsync=True)
    try:
        assert first.put_block(b"1" * 16, b"durable")
        with pytest.raises(ConfigError, match="in use by another ayaka process"):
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


def test_tiny_ttl_seconds_clamps_to_at_least_one_ns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    now = 1_000_000_000_000
    monkeypatch.setattr(time, "time_ns", lambda: now)
    store = DiskKVStore(tmp_path, max_bytes=8192, min_free_bytes=0, ttl_seconds=1e-12)
    key = b"t" * 16
    assert store.put_block(key, b"tiny-ttl")
    [published] = list(tmp_path.glob("*.ayk"))
    # Pin entry stamp to `now` so age == 0 ns; ttl_ns == 1 keeps it valid until now + 1.
    store._lru[store._entry_key(1, key)] = (published, DISK_KV_ALIGN_BYTES, now)
    assert store.contains_block(key)
    assert store.get_block(key) == b"tiny-ttl"
    monkeypatch.setattr(time, "time_ns", lambda: now + 1)
    assert not store.contains_block(key)
    assert store.stats().used_bytes == 0


def test_startup_skips_entries_raising_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep = b"k" * 16
    broken_stat = b"s" * 16
    broken_read = b"r" * 16
    initial = DiskKVStore(tmp_path, max_bytes=16384, min_free_bytes=0)
    assert initial.put_block(keep, b"good")
    assert initial.put_block(broken_stat, b"stat-fails")
    assert initial.put_block(broken_read, b"read-fails")
    initial.close()

    real_stat = Path.stat
    real_record_owner = disk_store_module._record_owner

    def flaky_stat(self: Path, *args: object, **kwargs: object) -> object:
        if self.name == f"kv_{broken_stat.hex()}.ayk":
            raise OSError("transient stat error")
        return real_stat(self, *args, **kwargs)  # type: ignore[arg-type]

    def flaky_record_owner(path: Path, size: int, expected_kind: int) -> bytes | None:
        if path.name == f"kv_{broken_read.hex()}.ayk":
            raise PermissionError("locked on startup")
        return real_record_owner(path, size, expected_kind)

    monkeypatch.setattr(Path, "stat", flaky_stat)
    monkeypatch.setattr(disk_store_module, "_record_owner", flaky_record_owner)
    reopened = DiskKVStore(tmp_path, max_bytes=16384, min_free_bytes=0)
    assert reopened.stats().num_entries == 1
    assert reopened.stats().used_bytes == DISK_KV_ALIGN_BYTES
    assert reopened.get_block(keep) == b"good"


def test_get_raw_catches_oserror_and_preserves_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = b"e" * 16
    store = DiskKVStore(tmp_path, max_bytes=8192, min_free_bytes=0, use_native_direct_io=False)
    assert store.put_block(digest, b"payload")

    # Case 1: OSError with unlink allowed removes entry and drops used_bytes to 0.
    def fail_read(self: Path) -> bytes:
        raise OSError("io read failure")

    monkeypatch.setattr(Path, "read_bytes", fail_read)
    assert store.get_block(digest) is None
    assert store.stats().misses == 1
    assert store.stats().used_bytes == 0
    assert not list(tmp_path.glob("*.ayk"))

    # Case 2: PermissionError on both read and unlink keeps used_bytes matching disk.
    monkeypatch.undo()
    assert store.put_block(digest, b"payload2")
    real_unlink = Path.unlink

    def deny_read(self: Path) -> bytes:
        raise PermissionError("locked by reader")

    def deny_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.suffix == ".ayk":
            raise PermissionError("still open")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "read_bytes", deny_read)
    monkeypatch.setattr(Path, "unlink", deny_unlink)
    assert store.get_block(digest) is None
    assert store.stats().used_bytes == DISK_KV_ALIGN_BYTES
    assert len(list(tmp_path.glob("*.ayk"))) == 1


def test_permission_error_on_replace_and_eviction_keeps_used_bytes_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    k1, k2, k3 = b"1" * 16, b"2" * 16, b"3" * 16
    store = DiskKVStore(tmp_path, max_bytes=2 * DISK_KV_ALIGN_BYTES, min_free_bytes=0)
    assert store.put_block(k1, b"alpha")
    assert store.put_block(k2, b"beta")

    real_replace = Path.replace
    real_unlink = Path.unlink

    def deny_replace(self: Path, target: Path) -> Path:
        if target.name == f"kv_{k1.hex()}.ayk":
            raise PermissionError("reader holds file open")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", deny_replace)
    # Identical payload avoids os.replace altogether and succeeds.
    assert store.put_block(k1, b"alpha")
    # Different payload hits PermissionError on replace, returns False, and keeps original.
    assert not store.put_block(k1, b"alpha-new")
    assert store.get_block(k1) == b"alpha"
    assert store.stats().used_bytes == 2 * DISK_KV_ALIGN_BYTES
    assert not list(tmp_path.glob("*.part"))
    monkeypatch.undo()

    # Now lock k2 against unlink while evicting: store evicts k1 instead and keeps used_bytes exact.
    def deny_k2_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name == f"kv_{k2.hex()}.ayk":
            raise PermissionError("reader holds k2 open")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", deny_k2_unlink)
    assert not store.delete(k2)
    assert store.stats().used_bytes == 2 * DISK_KV_ALIGN_BYTES
    assert store.put_block(k3, b"gamma")
    assert store.get_block(k1) is None
    assert store.get_block(k2) == b"beta"
    assert store.get_block(k3) == b"gamma"
    assert store.stats().used_bytes == sum(p.stat().st_size for p in tmp_path.glob("*.ayk"))

    # Even if every victim is locked on unlink, used_bytes stays equal to disk occupancy.
    def deny_all_ayk_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.suffix == ".ayk":
            raise PermissionError("all entries locked")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", deny_all_ayk_unlink)
    k4 = b"4" * 16
    assert store.put_block(k4, b"delta")
    assert store.stats().used_bytes == sum(p.stat().st_size for p in tmp_path.glob("*.ayk"))
    monkeypatch.undo()
    assert store.delete(k2)
    assert store.stats().used_bytes == sum(p.stat().st_size for p in tmp_path.glob("*.ayk"))


@pytest.mark.parametrize(
    "bad_ttl",
    [0, 0.0, -1, -0.5, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_ttl_seconds_raises_value_error(tmp_path: Path, bad_ttl: float) -> None:
    with pytest.raises(ValueError, match="ttl_seconds"):
        DiskKVStore(tmp_path, ttl_seconds=bad_ttl)


def test_permission_error_in_tenant_eviction_prune_and_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    now = time.time_ns()
    monkeypatch.setattr(time, "time_ns", lambda: now)

    tenant_a = b"a" * 16
    tenant_b = b"b" * 16
    k1, k2, k3, k4 = b"1" * 16, b"2" * 16, b"3" * 16, b"4" * 16
    store = DiskKVStore(
        tmp_path,
        max_bytes=10 * DISK_KV_ALIGN_BYTES,
        min_free_bytes=0,
        max_tenant_bytes=2 * DISK_KV_ALIGN_BYTES,
        ttl_seconds=10.0,
    )
    assert store.put_block(k1, b"a1", tenant=tenant_a)
    assert store.put_block(k2, b"a2", tenant=tenant_a)
    assert store.put_block(k3, b"b3", tenant=tenant_b)

    real_unlink = Path.unlink
    locked: set[str] = {f"kv_{k1.hex()}.ayk"}

    def guarded_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name in locked:
            raise PermissionError(f"locked: {self.name}")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", guarded_unlink)

    # Tenant A eviction skips locked k1 and evicts k2 instead; accounting stays exact.
    assert store.put_block(k4, b"a4", tenant=tenant_a)
    assert store.get_block(k1) == b"a1"
    assert store.get_block(k2) is None
    assert store.get_block(k3) == b"b3"
    assert store.get_block(k4) == b"a4"
    assert store._tenant_usage == {
        tenant_a: 2 * DISK_KV_ALIGN_BYTES,
        tenant_b: DISK_KV_ALIGN_BYTES,
    }
    assert store.stats().used_bytes == sum(p.stat().st_size for p in tmp_path.glob("*.ayk"))

    # Expire all entries; prune_expired removes unlocked k3 & k4, leaves locked k1 intact.
    monkeypatch.setattr(time, "time_ns", lambda: now + 20_000_000_000)
    assert store.prune_expired() == 2
    assert store.stats().num_entries == 1
    assert store._tenant_usage == {tenant_a: DISK_KV_ALIGN_BYTES}
    assert store.stats().used_bytes == sum(p.stat().st_size for p in tmp_path.glob("*.ayk"))

    # Reset TTL and add k3 again, then clear while k1 is still locked.
    monkeypatch.setattr(time, "time_ns", lambda: now + 21_000_000_000)
    assert store.put_block(k3, b"b3-new", tenant=tenant_b)
    store.clear()
    assert store.stats().num_entries == 1
    assert store._tenant_usage == {tenant_a: DISK_KV_ALIGN_BYTES}
    assert store.stats().used_bytes == sum(p.stat().st_size for p in tmp_path.glob("*.ayk"))

    # Once k1 is unlocked, clear() removes it cleanly.
    locked.clear()
    store.clear()
    assert store.stats().num_entries == 0
    assert store.stats().used_bytes == 0
    assert store._tenant_usage == {}
    assert store._tenant_lrus == {}
    assert not list(tmp_path.glob("*.ayk"))
