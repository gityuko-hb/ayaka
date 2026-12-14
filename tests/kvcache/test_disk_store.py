"""Unit tests for L3 NVMe Direct I/O DiskKVStore and doctor OS offload readiness probes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from ayaka.entrypoints.cli._doctor import run_doctor
from ayaka.kvcache.disk_store import (
    DISK_KV_ALIGN_BYTES,
    DiskKVStore,
    direct_io_backend_name,
    probe_large_pages,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


def test_disk_kv_store_4kib_alignment_atomic_publish_and_lru_eviction(tmp_path: Path) -> None:
    store = DiskKVStore(tmp_path, max_bytes=3 * DISK_KV_ALIGN_BYTES, min_free_bytes=0)
    k1 = b"\x01" * 16
    k2 = b"\x02" * 16
    k3 = b"\x03" * 16
    k4 = b"\x04" * 16
    p1 = b"kv-block-alpha-" * 100
    p2 = b"gdn-state-beta-" * 100
    p3 = b"kv-block-gamma-" * 100
    p4 = b"kv-block-delta-" * 100

    assert store.put_block(k1, p1)
    assert store.put_state(k2, p2)
    assert store.put_block(k3, p3)

    files = list(tmp_path.iterdir())
    assert len(files) == 3
    for path in files:
        assert path.suffix == ".ayk"
        assert path.stat().st_size % DISK_KV_ALIGN_BYTES == 0

    assert store.get_block(k1) == p1
    assert store.get_state(k2) == p2
    assert store.get_block(k4) is None

    # Touching k1 and k2 makes k3 the LRU victim when inserting k4.
    assert store.put_block(k4, p4)
    assert store.get_block(k3) is None
    assert store.get_block(k4) == p4
    stats = store.stats()
    assert stats.evictions >= 1
    assert stats.hits >= 3
    assert stats.misses >= 2
    assert stats.backend in {
        "win_ioring",
        "win_overlapped",
        "linux_io_uring_ready",
        "posix_odirect",
        "python_aligned",
    }


def test_direct_io_probes_and_doctor_offload_check() -> None:
    backend = direct_io_backend_name()
    assert backend in {
        "win_ioring",
        "win_overlapped",
        "linux_io_uring_ready",
        "posix_odirect",
        "python_aligned",
    }
    lp_size, lp_priv = probe_large_pages()
    assert lp_size >= 0
    assert isinstance(lp_priv, bool)

    report = run_doctor()
    names = {c.name for c in report.checks}
    assert "os_offload_readiness" in names
