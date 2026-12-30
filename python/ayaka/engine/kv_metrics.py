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

_SEALKV_TIERED_COUNTERS: tuple[tuple[str, str], ...] = (
    ("groups_published_total", "SealKV Tiered cold groups published"),
    ("groups_retired_total", "SealKV Tiered cold groups retired"),
    ("groups_prefix_hits_total", "SealKV Tiered cold group prefix dedup hits"),
    ("groups_requested_total", "SealKV Tiered candidate groups summed over rows and KV heads"),
    ("groups_read_total", "SealKV Tiered groups fetched summed over rows and KV heads"),
    ("guard_escalations_total", "SealKV Tiered guard escalation rounds"),
    ("guard_full_fallbacks_total", "SealKV Tiered guard full-scan fallbacks"),
    ("h2d_bytes_total", "SealKV Tiered host-to-GPU cold slab bytes transferred"),
    ("d2h_bytes_total", "SealKV Tiered GPU-to-host cold slab bytes offloaded"),
)

_SEALKV_TIERED_GAUGES: tuple[tuple[str, str], ...] = (
    ("groups_live", "Live SealKV Tiered cold groups in host RAM"),
    ("groups_retiring", "Retiring SealKV Tiered cold groups awaiting WAR"),
    ("groups_free", "Free SealKV Tiered cold group slots"),
    ("host_cold_bytes_used", "Host RAM bytes occupied by live SealKV Tiered cold groups"),
    ("gpu_index_bytes", "GPU VRAM bytes reserved by the SealKV Tiered group index"),
)


class KVCacheCollector:
    """Expose cumulative engine counters and live queue depth without request labels."""

    def __init__(self, kv: KVCacheManager) -> None:
        self._kv = weakref.ref(kv)
        self._lock = threading.Lock()
        self._had_disk = kv.disk_prefix is not None
        self._last_disk_stats: DiskPrefixStats | None = None
        sealkv = kv.sealkv_manager
        self._had_tiered = sealkv is not None and sealkv.tiered_active

    def describe(self) -> Iterator[Metric]:
        for name, description in _TIER_COUNTERS:
            yield CounterMetricFamily(f"ayaka_kv_{name}", description)
        if self._had_disk or self._last_disk_stats is not None:
            for name, description in _SSD_COUNTERS:
                yield CounterMetricFamily(f"ayaka_kv_ssd_{name}", description)
            yield GaugeMetricFamily("ayaka_kv_ssd_pending_bytes", "Bytes in the writer queue")
            yield GaugeMetricFamily("ayaka_kv_ssd_used_bytes", "Aligned bytes on disk")
        if self._had_tiered:
            for name, description in _SEALKV_TIERED_COUNTERS:
                yield CounterMetricFamily(f"ayaka_sealkv_tiered_{name}", description)
            for name, description in _SEALKV_TIERED_GAUGES:
                yield GaugeMetricFamily(f"ayaka_sealkv_tiered_{name}", description)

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
        if stats is not None:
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
        sealkv = kv.sealkv_manager
        if sealkv is not None and sealkv.tiered_active:
            with self._lock:
                self._had_tiered = True
            tstats = sealkv.tiered_stats()
            t_counters = (
                tstats.groups_published_total,
                tstats.groups_retired_total,
                tstats.groups_prefix_hits,
                tstats.groups_requested_total,
                tstats.groups_read_total,
                tstats.guard_escalations_total,
                tstats.guard_full_fallbacks_total,
                tstats.h2d_bytes_total,
                tstats.d2h_bytes_total,
            )
            for (name, description), value in zip(_SEALKV_TIERED_COUNTERS, t_counters, strict=True):
                yield CounterMetricFamily(f"ayaka_sealkv_tiered_{name}", description, value=value)
            t_gauges = (
                tstats.groups_live,
                tstats.groups_retiring,
                tstats.groups_free,
                tstats.host_cold_bytes_used,
                tstats.gpu_index_bytes,
            )
            for (name, description), value in zip(_SEALKV_TIERED_GAUGES, t_gauges, strict=True):
                yield GaugeMetricFamily(f"ayaka_sealkv_tiered_{name}", description, value=value)
