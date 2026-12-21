"""Stat logger implementations: interval logging and Prometheus export."""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Protocol

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

if TYPE_CHECKING:
    from collections.abc import Callable

    from ayaka.metrics.stats import IterationStats

__all__ = ["LoggingStatLogger", "PrometheusStatLogger", "StatLogger"]

_LOG = logging.getLogger("ayaka.engine.stats")


class StatLogger(Protocol):
    """What a stat logger must implement; ``record`` fans out every step."""

    def record(self, stats: IterationStats) -> None: ...

    def log(self) -> None: ...


class LoggingStatLogger:
    """Aggregate between log intervals and emit one throughput line.

    Throughput is wall-clock tokens/second across the whole interval, matching
    vLLM's engine-level generation throughput semantics.
    """

    def __init__(self, *, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._reset()

    def _reset(self) -> None:
        self._started = self._clock()
        self._new_tokens = 0
        self._scheduled_tokens = 0
        self._settled = 0
        self._preempted = 0
        self._finished = 0
        self._aborted = 0
        self._failed = 0
        self._last_running = 0
        self._last_waiting = 0

    def record(self, stats: IterationStats) -> None:
        with self._lock:
            self._new_tokens += stats.num_new_tokens
            self._scheduled_tokens += stats.num_scheduled_tokens
            self._settled += stats.num_settled
            self._preempted += stats.num_preempted
            self._finished += stats.num_finished
            self._aborted += stats.num_aborted
            self._failed += stats.num_failed
            self._last_running = stats.num_running
            self._last_waiting = stats.num_waiting

    def log(self) -> None:
        with self._lock:
            now = self._clock()
            elapsed = now - self._started
            if elapsed <= 0:
                return
            new_rate = self._new_tokens / elapsed
            scheduled_rate = self._scheduled_tokens / elapsed
            line = (
                "Engine stats: running=%d waiting=%d "
                "output_tokens=%d (%.1f tok/s) scheduled_tokens=%d (%.1f tok/s) "
                "settled=%d finished=%d aborted=%d failed=%d preempted=%d over %.1fs"
            )
            args = (
                self._last_running,
                self._last_waiting,
                self._new_tokens,
                new_rate,
                self._scheduled_tokens,
                scheduled_rate,
                self._settled,
                self._finished,
                self._aborted,
                self._failed,
                self._preempted,
                elapsed,
            )
            self._reset()
        _LOG.info(line, *args)


class PrometheusStatLogger:
    """Bounded-label engine metrics on a dedicated registry."""

    def __init__(self, *, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()
        self._running = Gauge(
            "ayaka_engine_running_requests",
            "Scheduler running requests",
            registry=self.registry,
        )
        self._waiting = Gauge(
            "ayaka_engine_waiting_requests",
            "Scheduler waiting requests",
            registry=self.registry,
        )
        self._new_tokens = Counter(
            "ayaka_engine_output_tokens",
            "Published output tokens",
            registry=self.registry,
        )
        self._scheduled_tokens = Counter(
            "ayaka_engine_scheduled_tokens",
            "Tokens sent to the executor (prefill + decode queries)",
            registry=self.registry,
        )
        self._requests = Counter(
            "ayaka_engine_terminal_requests",
            "Requests reaching a terminal outcome",
            ["reason"],
            registry=self.registry,
        )
        self._preemptions = Counter(
            "ayaka_engine_preemptions_total",
            "Preemption events",
            registry=self.registry,
        )
        self._pressure = Gauge(
            "ayaka_engine_kv_pressure_level",
            "KV cache pressure level (0=normal, 1=high, 2=critical)",
            registry=self.registry,
        )
        self._oom_recoveries = Counter(
            "ayaka_engine_oom_recoveries_total",
            "Step-level out-of-memory recoveries",
            registry=self.registry,
        )
        self._host_stored = Gauge(
            "ayaka_kv_host_stored_blocks",
            "Host-RAM KV blocks stored",
            registry=self.registry,
        )
        self._host_offloads = Counter(
            "ayaka_kv_host_offloads_total",
            "Evicted KV blocks offloaded to host RAM",
            registry=self.registry,
        )
        self._host_promotions = Counter(
            "ayaka_kv_host_promotions_total",
            "Raw HostKVStore blocks promoted back to device (excludes SealKV sealed middle)",
            registry=self.registry,
        )
        self._step = Histogram(
            "ayaka_engine_step_seconds",
            "Engine step duration",
            buckets=(0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0),
            registry=self.registry,
        )
        host_buckets = (0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.05, 0.1)
        self._schedule = Histogram(
            "ayaka_engine_schedule_seconds",
            "Host time planning a step before the runner starts it",
            buckets=host_buckets,
            registry=self.registry,
        )
        self._output = Histogram(
            "ayaka_engine_output_seconds",
            "Host time applying a step and processing its outputs (detokenizing included)",
            buckets=host_buckets,
            registry=self.registry,
        )
        self._spec_drafted = Counter(
            "ayaka_spec_draft_tokens",
            "Draft tokens proposed and verified",
            registry=self.registry,
        )
        self._spec_accepted = Counter(
            "ayaka_spec_accepted_tokens",
            "Draft tokens accepted by verification",
            registry=self.registry,
        )
        self._spec_rounds = Counter(
            "ayaka_spec_rounds",
            "Speculative verification rounds",
            registry=self.registry,
        )
        self._spec_disabled = Counter(
            "ayaka_spec_disabled",
            "Rounds where speculation was skipped for a request, by reason",
            ["reason"],
            registry=self.registry,
        )

    def record(self, stats: IterationStats) -> None:
        self._running.set(stats.num_running)
        self._waiting.set(stats.num_waiting)
        if stats.num_new_tokens:
            self._new_tokens.inc(stats.num_new_tokens)
        if stats.num_scheduled_tokens:
            self._scheduled_tokens.inc(stats.num_scheduled_tokens)
        if stats.num_preempted:
            self._preemptions.inc(stats.num_preempted)
        self._pressure.set(_PRESSURE_GAUGE.get(stats.pressure_level, 0))
        if stats.num_oom_recoveries:
            self._oom_recoveries.inc(stats.num_oom_recoveries)
        self._host_stored.set(stats.host_kv_stored_blocks)
        if stats.host_kv_offloads:
            self._host_offloads.inc(stats.host_kv_offloads)
        if stats.host_kv_promotions:
            self._host_promotions.inc(stats.host_kv_promotions)
        if stats.num_finished:
            self._requests.labels("finished").inc(stats.num_finished)
        if stats.num_aborted:
            self._requests.labels("aborted").inc(stats.num_aborted)
        if stats.num_failed:
            self._requests.labels("failed").inc(stats.num_failed)
        if stats.spec_draft_tokens:
            self._spec_drafted.inc(stats.spec_draft_tokens)
        if stats.spec_accepted_tokens:
            self._spec_accepted.inc(stats.spec_accepted_tokens)
        if stats.spec_rounds:
            self._spec_rounds.inc(stats.spec_rounds)
        for reason, count in stats.spec_disabled:
            if count:
                self._spec_disabled.labels(reason).inc(count)
        self._step.observe(stats.step_seconds)
        self._schedule.observe(stats.schedule_seconds)
        self._output.observe(stats.output_seconds)

    def log(self) -> None:
        return None  # Prometheus scrape pulls lazily; nothing to emit


_PRESSURE_GAUGE = {"normal": 0, "high": 1, "critical": 2}
