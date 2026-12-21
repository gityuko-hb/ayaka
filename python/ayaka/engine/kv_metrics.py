"""Collect prefix and SSD metrics at scrape time without adding work to decode."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

if TYPE_CHECKING:
    from collections.abc import Iterator

    from prometheus_client.metrics_core import Metric

    from ayaka.kvcache.manager import KVCacheManager


class KVCacheCollector:
    """Expose cumulative engine counters and live queue depth without request labels."""

    def __init__(self, kv: KVCacheManager) -> None:
        self._kv = weakref.ref(kv)

    def collect(self) -> Iterator[Metric]:
        kv = self._kv()
        if kv is None:
            return
        tiers = kv.tier_stats()
        for name, description, value in (
            ("vram_hit_blocks", "Prefix blocks found in VRAM", tiers.vram_hit_blocks),
            ("ram_promoted_blocks", "Prefix blocks restored from RAM", tiers.ram_promoted_blocks),
            ("ssd_promoted_blocks", "Prefix blocks restored from SSD", tiers.disk_promoted_blocks),
            ("ram_batch_promotes", "Batched RAM promotions", tiers.ram_batch_promotes),
            ("sealkv_snapshot_hits", "SealKV snapshots promoted", tiers.sealkv_snapshot_hits),
            ("promote_seconds", "Wall time promoting prefixes", tiers.promote_ms_total / 1000),
        ):
            yield CounterMetricFamily(f"ayaka_kv_{name}", description, value=value)
        disk = kv.disk_prefix
        if disk is None:
            return
        stats = disk.stats()
        for name, description, count in (
            ("writes_completed", "Successfully published records", stats.writes_completed),
            ("writes_dropped", "Writes rejected by storage or queue limits", stats.writes_dropped),
            ("write_errors", "Failed writes", stats.write_errors),
            ("read_hits", "Successful on-disk reads", stats.read_hits_disk),
            ("pending_hits", "Hits on unpublished records", stats.read_hits_pending),
            ("read_misses", "Missing or invalid records", stats.read_misses),
            ("cost_gate_skips", "Restore attempts skipped by cost policy", stats.cost_gate_skips),
        ):
            yield CounterMetricFamily(f"ayaka_kv_ssd_{name}", description, value=count)
        yield GaugeMetricFamily(
            "ayaka_kv_ssd_pending_bytes", "Bytes in the writer queue", value=stats.pending_bytes
        )
        yield GaugeMetricFamily(
            "ayaka_kv_ssd_used_bytes", "Aligned bytes on disk", value=disk.store.stats().used_bytes
        )
