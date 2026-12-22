"""Collect prefix and SSD metrics at scrape time without adding work to decode."""

from __future__ import annotations

import threading
import weakref
from typing import TYPE_CHECKING

from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

if TYPE_CHECKING:
    from collections.abc import Iterator

    from prometheus_client.metrics_core import Metric

    from ayaka.kvcache.disk_prefix import DiskPrefixStats
    from ayaka.kvcache.manager import KVCacheManager

__all__ = ["KVCacheCollector"]

_TIER_COUNTERS: tuple[tuple[str, str], ...] = (
    ("vram_hit_blocks", "Prefix blocks found in VRAM"),
    (
        "ram_promoted_blocks",
        "Committed prefix blocks restored from host RAM (includes SealKV sealed middle)",
    ),
    ("ssd_promoted_blocks", "Committed prefix blocks restored from SSD"),
    ("ram_batch_promotes", "Batched RAM promotions"),
    ("sealkv_snapshot_hits", "SealKV snapshots promoted"),
    ("promote_seconds", "Wall time promoting prefixes"),
)

_SSD_COUNTERS: tuple[tuple[str, str], ...] = (
    ("writes_completed", "Successfully published records"),
    ("writes_dropped", "Writes rejected by storage or queue limits"),
    ("write_errors", "Failed writes"),
    ("read_hits", "Successful on-disk reads"),
    ("pending_hits", "Hits on unpublished records"),
    ("read_misses", "Missing or invalid records"),
    ("cost_gate_skips", "Restore attempts skipped by cost policy"),
)


class KVCacheCollector:
    """Expose cumulative engine counters and live queue depth without request labels."""

    def __init__(self, kv: KVCacheManager) -> None:
        self._kv = weakref.ref(kv)
        self._lock = threading.Lock()
        self._had_disk = kv.disk_prefix is not None
        self._last_disk_stats: DiskPrefixStats | None = None

    def describe(self) -> Iterator[Metric]:
        for name, description in _TIER_COUNTERS:
            yield CounterMetricFamily(f"ayaka_kv_{name}", description)
        if self._had_disk or self._last_disk_stats is not None:
            for name, description in _SSD_COUNTERS:
                yield CounterMetricFamily(f"ayaka_kv_ssd_{name}", description)
            yield GaugeMetricFamily("ayaka_kv_ssd_pending_bytes", "Bytes in the writer queue")
            yield GaugeMetricFamily("ayaka_kv_ssd_used_bytes", "Aligned bytes on disk")

    def collect(self) -> Iterator[Metric]:
        kv = self._kv()
        if kv is None:
            return
        tiers = kv.tier_stats()
        values = (
            tiers.vram_hit_blocks,
            tiers.ram_promoted_blocks,
            tiers.disk_promoted_blocks,
            tiers.ram_batch_promotes,
            tiers.sealkv_snapshot_hits,
            tiers.promote_ms_total / 1000,
        )
        for (name, description), value in zip(_TIER_COUNTERS, values, strict=True):
            yield CounterMetricFamily(f"ayaka_kv_{name}", description, value=value)
        disk = kv.disk_prefix
        with self._lock:
            if disk is not None:
                self._had_disk = True
                stats = disk.stats()
                self._last_disk_stats = stats
                pending_bytes = stats.pending_bytes
                used_bytes = disk.store.stats().used_bytes
            else:
                stats = self._last_disk_stats
                pending_bytes = 0
                used_bytes = 0
        if stats is None:
            return
        counts = (
            stats.writes_completed,
            stats.writes_dropped,
            stats.write_errors,
            stats.read_hits_disk,
            stats.read_hits_pending,
            stats.read_misses,
            stats.cost_gate_skips,
        )
        for (name, description), count in zip(_SSD_COUNTERS, counts, strict=True):
            yield CounterMetricFamily(f"ayaka_kv_ssd_{name}", description, value=count)
        yield GaugeMetricFamily(
            "ayaka_kv_ssd_pending_bytes", "Bytes in the writer queue", value=pending_bytes
        )
        yield GaugeMetricFamily(
            "ayaka_kv_ssd_used_bytes", "Aligned bytes on disk", value=used_bytes
        )
