"""Unit & native tests for UnifiedArena, L3 NVMe DiskKVStore (IoRing/O_DIRECT), and doctor."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import CapacityError
from ayaka.entrypoints.cli._doctor import run_doctor
from ayaka.kvcache.arena import BandKind, UnifiedArena
from ayaka.kvcache.disk_store import (
    DISK_KV_ALIGN_BYTES,
    DiskKVStore,
    direct_io_backend_name,
    probe_large_pages,
)
from ayaka.scheduler.backend import resolve_scheduler_backend

pytestmark = pytest.mark.unit


def test_unified_arena_two_ended_war_deferred_and_compaction() -> None:
    arena = UnifiedArena(16)
    gdn = arena.acquire(BandKind.GDN_STATE, 4)
    kv = arena.acquire(BandKind.KV, 4)
    tiles = arena.acquire(BandKind.TILE, 2)

    assert arena.resolve(gdn[0]) == 0
    assert arena.resolve(gdn[3]) == 3
    assert arena.resolve(kv[0]) == 15
    assert arena.resolve(kv[3]) == 12
    for vp in tiles:
        phys = arena.resolve(vp)
        assert phys is not None
        assert 4 <= phys < 12
    arena.check_integrity()

    # WAR-safe deferred free: logical free immediate, physical retained until fwd_id retires.
    arena.free(BandKind.GDN_STATE, gdn[1:3], fwd_id=7)
    assert arena.resolve(gdn[1]) is None
    assert arena.stats().pending_free == 2
    assert arena.flush_opportunistic(BandKind.GDN_STATE, max_moves=8) == ()
    arena.check_integrity()

    reclaimed = arena.on_step_processed(7)
    assert reclaimed == 2
    assert arena.stats().pending_free == 0

    moves = arena.flush_opportunistic(BandKind.GDN_STATE, max_moves=8)
    assert len(moves) == 1
    assert moves[0].src_phys == 3
    assert moves[0].dst_phys == 1
    assert arena.resolve(gdn[3]) == 1
    assert arena.stats().low_frontier == 2
    arena.check_integrity()

    # KV compaction from high end down
    arena.free(BandKind.KV, (kv[0],), fwd_id=None)
    kv_moves = arena.flush_opportunistic(BandKind.KV, max_moves=8)
    assert len(kv_moves) == 1
    assert kv_moves[0].src_phys == 12
    assert kv_moves[0].dst_phys == 15
    assert arena.resolve(kv[3]) == 15
    assert arena.stats().high_frontier == 13
    # TILE band is never compacted
    assert arena.flush_opportunistic(BandKind.TILE, max_moves=8) == ()
    arena.check_integrity()


def test_unified_arena_fail_fast_leaves_state_unchanged() -> None:
    arena = UnifiedArena(4)
    arena.acquire(BandKind.KV, 3)
    before = arena.stats()
    with pytest.raises(CapacityError):
        arena.acquire(BandKind.GDN_STATE, 2)
    assert arena.stats() == before
    arena.check_integrity()


def test_disk_kv_store_4k_aligned_atomic_publish_and_lru(tmp_path: Path) -> None:
    store = DiskKVStore(tmp_path, max_bytes=3 * DISK_KV_ALIGN_BYTES, min_free_bytes=0)
    k1, k2, k3, k4 = b"\x01" * 16, b"\x02" * 16, b"\x03" * 16, b"\x04" * 16
    p1 = b"kv-block-alpha-" * 100
    p2 = b"gdn-state-beta-" * 100
    p3 = b"kv-block-gamma-" * 100
    p4 = b"kv-block-delta-" * 100

    assert store.put_block(k1, p1)
    assert store.put_state(k2, p2)
    assert store.put_block(k3, p3)

    # Every published file is exact 4 KiB multiple and no temp .part files remain.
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


def test_scheduler_backend_config_and_fallback() -> None:
    cfg = SchedulerConfig(backend="rust")
    assert cfg.backend == "rust"
    info = resolve_scheduler_backend("rust")
    assert info.requested == "rust"
    assert info.active in ("python", "rust")


def test_python_vs_rust_unified_arena_parity(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    target_dir = repo_root / "rust" / "target"
    lib = next(
        (
            p
            for p in (
                target_dir / "release" / "ayaka_native.dll",
                target_dir / "release" / "libayaka_native.so",
                target_dir / "debug" / "ayaka_native.dll",
                target_dir / "debug" / "libayaka_native.so",
            )
            if p.is_file()
        ),
        None,
    )
    if lib is None:
        pytest.skip("ayaka_native Rust extension not built")

    suffix = ".pyd" if sys.platform == "win32" else ".so"
    staged = tmp_path / f"ayaka_native_arena{suffix}"
    shutil.copy2(lib, staged)
    spec = importlib.util.spec_from_file_location("ayaka_native", staged)
    assert spec is not None
    assert spec.loader is not None
    mod: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    py_arena = UnifiedArena(16)
    rs_arena = mod.NativeUnifiedArena(16)

    py_g = py_arena.acquire(BandKind.GDN_STATE, 4)
    rs_g = tuple(rs_arena.acquire("gdn_state", 4))
    py_k = py_arena.acquire(BandKind.KV, 4)
    rs_k = tuple(rs_arena.acquire("kv", 4))
    assert py_g == rs_g
    assert py_k == rs_k
    for vp in (*py_g, *py_k):
        assert py_arena.resolve(vp) == rs_arena.resolve(vp)

    py_arena.free(BandKind.GDN_STATE, py_g[1:3], fwd_id=9)
    rs_arena.free("gdn_state", list(rs_g[1:3]), 9)
    assert py_arena.stats().pending_free == rs_arena.stats().pending_free == 2
    assert py_arena.on_step_processed(9) == rs_arena.on_step_processed(9) == 2

    py_moves = [
        (m.vpage, m.src_phys, m.dst_phys)
        for m in py_arena.flush_opportunistic(BandKind.GDN_STATE)
    ]
    rs_moves = list(rs_arena.flush_opportunistic("gdn_state"))
    assert py_moves == rs_moves
    py_arena.check_integrity()
    rs_arena.check_integrity()
