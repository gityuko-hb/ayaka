"""Unit tests for KVCacheCollector lifecycle, descriptors, and monotonic SSD retention."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
from prometheus_client import CollectorRegistry

from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.core.params import SamplingParams
from ayaka.core.request import GenerateRequest
from ayaka.core.types import KVLayoutKind, RequestId
from ayaka.engine.build import build_engine
from ayaka.engine.kv_metrics import KVCacheCollector
from ayaka.kvcache.disk_prefix import DiskPrefix
from ayaka.kvcache.disk_store import DiskKVStore
from ayaka.kvcache.host_store import HostKVStore
from ayaka.kvcache.manager import KVCacheManager
from ayaka.kvcache.sealkv_manager import SealKVSessionManager
from ayaka.kvcache.storage.spec import KVGroup, KVSpec
from ayaka.metrics.loggers import PrometheusStatLogger
from ayaka.utils.dtypes import DType

torch: Any = pytest.importorskip("torch")

from tiny_model import tiny_engine_config, tiny_tokenizer, write_tiny_gpt2  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


def _run_one(engine: Any, prompt: str, *, salt: str = "s") -> None:
    engine.add_request(
        GenerateRequest(
            request_id=RequestId("r"),
            prompt=prompt,
            cache_salt=salt,
            prefix_cache=True,
            sampling=SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True),
        ),
        stream=True,
    )
    while engine.has_unfinished:
        for out in engine.step():
            assert not out.error


def test_kv_collector_describe_unregister_and_rebuild(tmp_path: Path) -> None:
    src = write_tiny_gpt2(tmp_path / "model").directory
    cfg = replace(
        tiny_engine_config(src),
        host_memory=HostMemoryConfig(
            enabled=True,
            max_host_kv_mb=4,
            pinned=False,
            allow_pageable=True,
            disk_kv_dir=str(tmp_path / "disk"),
            disk_kv_max_mb=4,
        ),
    )
    registry = CollectorRegistry()
    logger1 = PrometheusStatLogger(registry=registry)
    engine1 = build_engine(cfg, tokenizer=tiny_tokenizer(), stat_loggers=(logger1,))
    try:
        _run_one(engine1, "hello " * 16)
        assert registry.get_sample_value("ayaka_kv_ssd_writes_completed_total") is not None
        assert registry.get_sample_value("ayaka_kv_ssd_writes_dropped_total") == 0
        assert registry.get_sample_value("ayaka_kv_ssd_write_errors_total") == 0
        assert registry.get_sample_value("ayaka_kv_ssd_cost_gate_skips_total") == 0
        assert registry.get_sample_value("ayaka_kv_sealkv_snapshot_hits_total") == 0
        assert registry.get_sample_value("ayaka_kv_ssd_promoted_blocks_total") == 0
    finally:
        engine1.shutdown()

    # Rebuilding with the same PrometheusStatLogger/registry must succeed without duplicate
    # timeseries errors from KVCacheCollector.
    engine2 = build_engine(cfg, tokenizer=tiny_tokenizer(), stat_loggers=(logger1,))
    try:
        _run_one(engine2, "hello " * 16)
        assert registry.get_sample_value("ayaka_kv_ssd_promoted_blocks_total") is not None
    finally:
        engine2.shutdown()


def test_kv_collector_all_ssd_counters_and_detach_retention(tmp_path: Path) -> None:
    from ayaka.kvcache.sealkv import SealKVPool, SealKVSpec

    src = write_tiny_gpt2(tmp_path / "model").directory
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=1,
        head_dim=64,
        dtype=DType.FP16,
        codec="sealkv_k4v2",
        sink_blocks=2,
        window_blocks=2,
    )
    pool = SealKVPool(spec, num_raw_blocks=8, num_sealed_blocks=8, device="cpu")
    mgr = SealKVSessionManager(pool, model_id="m", enable_prefix_cache=True)
    group = KVGroup(
        layer_ids=(0,),
        spec=KVSpec(
            num_layers=1,
            num_kv_heads=1,
            head_dim=64,
            dtype=DType.FP16,
            block_size=16,
            layout=KVLayoutKind.NHD,
            codec="sealkv_k4v2",
        ),
    )
    kv = KVCacheManager([group], [16], max_requests=4, max_blocks_per_request=8)
    kv.attach_sealkv(mgr, chunk_tokens=64, whole_chunks=False)
    raw = pool.raw_pool_view(group)
    host = HostKVStore([raw.group], capacity_blocks=4, pinned=False, allow_pageable=True)
    kv.attach_storage([raw], host, sealed_budget_bytes=mgr.sealed_block_bytes * 2)
    disk = DiskPrefix(
        DiskKVStore(tmp_path / "disk", max_bytes=4 * 1024 * 1024),
        src,
        "sealkv-metrics",
        max_pending_writes=64,
        max_pending_bytes=16384,
        cost_ratio=0.01,
    )
    kv.attach_disk(disk)
    collector = KVCacheCollector(kv)
    registry = CollectorRegistry()
    registry.register(collector)

    # describe() exposes descriptors without calling collect() side effects.
    described = {m.name for m in collector.describe()}
    assert "ayaka_kv_ssd_writes_dropped" in described
    assert "ayaka_kv_ssd_write_errors" in described
    assert "ayaka_kv_ssd_promoted_blocks" in described
    assert "ayaka_kv_sealkv_snapshot_hits" in described
    assert "ayaka_kv_ssd_cost_gate_skips" in described

    try:
        tokens = list(range(1, 97))
        rid = RequestId("seed")
        mgr.register_pending(rid, tokens)
        assert kv.allocate(rid, 96, kv.match_prefix(tokens, None))
        kv.commit(rid, 96)
        mgr.seal_eligible(rid, computed_tokens=96)
        assert kv.cache_blocks(rid, tokens, snapshot=True) >= 1
        disk.flush()
        kv.free(rid)
        mgr.release(rid)

        # Force one write drop (exceeds max_pending_bytes=16384) and one write error counter.
        dropped_before = disk.stats().writes_dropped
        disk.write_raw(b"oversized-drop", b"x" * 32768)
        with disk._lock:
            disk._write_errors += 1

        # Evict block 0 from raw pool -> promote from SSD via sink fallback increments
        # ayaka_kv_ssd_promoted_blocks_total.
        assert mgr.prefix_cache is not None
        digests = mgr.prefix_cache.digests(mgr.prefix_cache.root(None), tokens)
        b0 = mgr._raw_blocks.lookup(digests[0])
        assert b0 is not None
        held = [bid for bid in mgr._raw_blocks.free_queue() if bid != b0]
        for bid in held:
            mgr._raw_blocks.touch(bid)
        popped = mgr._raw_blocks.allocate()
        assert popped == b0
        mgr._raw_blocks.free(popped)
        mgr._raw_blocks.free_chain(held)

        # Trigger cost-gate skip on full snapshot: remove m2 from _host_sealed so it must
        # come from SSD, while b0 stays in HostKVStore RAM to verify both RAM + SSD promotions.
        from ayaka.kvcache.sealkv_manager import _mid_key

        m2_key = _mid_key(digests[2])
        m2 = mgr._sealed_blocks.lookup(m2_key)
        assert m2 is not None
        held_s = [sid for sid in mgr._sealed_blocks.free_queue() if sid != m2]
        for sid in held_s:
            mgr._sealed_blocks.touch(sid)
        popped_s = mgr._sealed_blocks.allocate()
        assert popped_s == m2
        mgr._sealed_blocks.free(popped_s)
        mgr._sealed_blocks.free_chain(held_s)
        mgr._host_sealed.pop(m2_key, None)
        mgr._host_sealed_bytes = sum(e.size for e in mgr._host_sealed.values())

        disk.record_prefill_rate(1_000_000_000, 1.0)
        kv.match_and_promote_prefix([*tokens, 999], None)

        # Allow restore again -> snapshot hits and SSD promoted blocks both increment.
        disk._ewma_prefill_tps = None
        res = kv.match_and_promote_prefix([*tokens, 999], None)
        assert res is not None
        assert res.num_blocks == 6

        assert registry.get_sample_value("ayaka_kv_ssd_writes_dropped_total") == dropped_before + 1
        assert registry.get_sample_value("ayaka_kv_ssd_write_errors_total") == 1
        assert registry.get_sample_value("ayaka_kv_ssd_cost_gate_skips_total") == 1
        assert registry.get_sample_value("ayaka_kv_sealkv_snapshot_hits_total") == 1
        promoted_ssd = registry.get_sample_value("ayaka_kv_ssd_promoted_blocks_total")
        assert promoted_ssd is not None
        assert promoted_ssd >= 1
        ram_promoted = registry.get_sample_value("ayaka_kv_ram_promoted_blocks_total")
        assert ram_promoted is not None
        assert ram_promoted == kv.tier_stats().ram_promoted_blocks

        # detach_storage() must retain monotonic SSD counters and zero gauges.
        before_dropped = registry.get_sample_value("ayaka_kv_ssd_writes_dropped_total")
        before_errors = registry.get_sample_value("ayaka_kv_ssd_write_errors_total")
        before_hits = registry.get_sample_value("ayaka_kv_sealkv_snapshot_hits_total")
        kv.detach_storage()
        assert registry.get_sample_value("ayaka_kv_ssd_writes_dropped_total") == before_dropped
        assert registry.get_sample_value("ayaka_kv_ssd_write_errors_total") == before_errors
        assert registry.get_sample_value("ayaka_kv_sealkv_snapshot_hits_total") == before_hits
        assert registry.get_sample_value("ayaka_kv_ssd_pending_bytes") == 0
        assert registry.get_sample_value("ayaka_kv_ssd_used_bytes") == 0
    finally:
        disk.close()
        host.close()
