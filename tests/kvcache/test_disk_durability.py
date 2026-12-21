"""Exercise the SSD store at real process boundaries with disposable data."""

from __future__ import annotations

import subprocess
import sys
import time
from typing import TYPE_CHECKING

import pytest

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
