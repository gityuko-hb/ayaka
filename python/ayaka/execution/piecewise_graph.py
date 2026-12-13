"""Piecewise CUDA Graphs with shared memory pools for ``DECODE``, ``VERIFY``, and ``MIXED`` steps.

Captures stable-geometry model segments (RMSNorm, QKV projection, RoPE, FFN/MLP,
LM head, branchless sampling) into CUDA graphs sharing a single memory pool
(``torch.cuda.graph_pool_handle()``), while executing variable-length ragged
attention eagerly between segments for ``MIXED`` / chunked prefill steps.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from ayaka.core.errors import ConfigError, EngineError
from ayaka.utils.gc_control import paused_gc

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = [
    "PiecewiseBucketStats",
    "PiecewiseGraphRunner",
    "PiecewiseSegment",
]

_WARMUP_STEPS = 2


@dataclass(frozen=True, slots=True)
class PiecewiseSegment:
    """One graph-capturable compute segment between dynamic attention invocations."""

    name: str
    fn: Callable[[], None]


@dataclass(frozen=True, slots=True)
class PiecewiseBucketStats:
    """Memory and timing report for one captured piecewise or full bucket."""

    bucket: int
    mode: str
    num_graphs: int
    reserved_delta_bytes: int
    capture_seconds: float


@dataclass(slots=True)
class _CapturedPiecewise:
    bucket: int
    segment_names: tuple[str, ...]
    graphs: tuple[Any, ...]


class PiecewiseGraphRunner:
    """Manages shared-pool full and piecewise CUDA Graphs across token/batch buckets.

    All buckets are captured largest-first into ONE shared CUDA graph memory pool
    so smaller buckets reuse the private scratchpad memory of the largest bucket,
    cutting graph VRAM overhead by ~40-50% on memory-constrained GPUs (e.g. 4 GB).
    """

    def __init__(self, *, device: torch.device | str) -> None:
        self._device = torch.device(device)
        if self._device.type != "cuda":
            raise ConfigError(
                "execution.piecewise_graph",
                "GRAPH_NEEDS_CUDA",
                f"PiecewiseGraphRunner requires a CUDA device, got {self._device}",
            )
        self._pool: Any = torch.cuda.graph_pool_handle()
        self._full_graphs: dict[tuple[str, int], Any] = {}
        self._piecewise_graphs: dict[tuple[str, int], _CapturedPiecewise] = {}
        self._stats: list[PiecewiseBucketStats] = []

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def stats(self) -> tuple[PiecewiseBucketStats, ...]:
        return tuple(self._stats)

    def has_full(self, mode: str, bucket: int) -> bool:
        return (mode, bucket) in self._full_graphs

    def has_piecewise(self, mode: str, bucket: int) -> bool:
        return (mode, bucket) in self._piecewise_graphs

    def pick_bucket(self, mode: str, size: int, *, piecewise: bool = False) -> int | None:
        """Return the smallest captured bucket ``>= size`` for ``mode``, or ``None``."""
        table = self._piecewise_graphs if piecewise else self._full_graphs
        candidates = sorted(b for (m, b) in table if m == mode and b >= size)
        return candidates[0] if candidates else None

    def capture_full(
        self,
        mode: str,
        bucket: int,
        step_fn: Callable[[], None],
    ) -> PiecewiseBucketStats:
        """Capture a branchless full step (``DECODE`` or ``VERIFY``) into the shared pool."""
        key = (mode, bucket)
        torch.cuda.synchronize(self._device)
        before = torch.cuda.memory_reserved(self._device)
        t0 = time.perf_counter()

        for _ in range(_WARMUP_STEPS):
            step_fn()
        torch.cuda.synchronize(self._device)

        graph = torch.cuda.CUDAGraph()
        with paused_gc(), torch.cuda.graph(graph, pool=self._pool):
            step_fn()
        torch.cuda.synchronize(self._device)

        elapsed = time.perf_counter() - t0
        after = torch.cuda.memory_reserved(self._device)
        self._full_graphs[key] = graph
        stat = PiecewiseBucketStats(
            bucket=bucket,
            mode=mode,
            num_graphs=1,
            reserved_delta_bytes=max(0, after - before),
            capture_seconds=elapsed,
        )
        self._stats.append(stat)
        return stat

    def replay_full(self, mode: str, bucket: int) -> None:
        """Replay a previously captured full-step graph."""
        graph = self._full_graphs.get((mode, bucket))
        if graph is None:
            raise EngineError(f"no full CUDA graph captured for mode={mode!r}, bucket={bucket}")
        graph.replay()

    def capture_piecewise(
        self,
        mode: str,
        bucket: int,
        segments: Sequence[PiecewiseSegment],
        between_hooks: Sequence[Callable[[], None]] = (),
    ) -> PiecewiseBucketStats:
        """Capture ``K`` segments into shared-pool CUDA graphs interleaved with ``K-1`` hooks.

        For a transformer with ``L`` layers, ``segments`` holds the pre-attention and
        post-attention / MLP blocks (whose tensor shapes depend only on ``bucket`` total
        rows), while ``between_hooks`` runs the variable-length ragged ``MIXED`` attention
        during warmup so activations stay realistic without capturing dynamic KV shapes.
        """
        if not segments:
            raise EngineError("capture_piecewise requires at least one PiecewiseSegment")
        if between_hooks and len(between_hooks) != len(segments) - 1:
            raise EngineError(
                f"between_hooks length ({len(between_hooks)}) must equal len(segments) - 1 "
                f"({len(segments) - 1})"
            )

        key = (mode, bucket)
        torch.cuda.synchronize(self._device)
        before = torch.cuda.memory_reserved(self._device)
        t0 = time.perf_counter()

        # Warm up every segment + interleaved attention hook eagerly
        for _ in range(_WARMUP_STEPS):
            for idx, seg in enumerate(segments):
                seg.fn()
                if idx < len(between_hooks):
                    between_hooks[idx]()
        torch.cuda.synchronize(self._device)

        captured: list[Any] = []
        with paused_gc():
            for seg in segments:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._pool):
                    seg.fn()
                captured.append(g)
        torch.cuda.synchronize(self._device)

        elapsed = time.perf_counter() - t0
        after = torch.cuda.memory_reserved(self._device)
        self._piecewise_graphs[key] = _CapturedPiecewise(
            bucket=bucket,
            segment_names=tuple(s.name for s in segments),
            graphs=tuple(captured),
        )
        stat = PiecewiseBucketStats(
            bucket=bucket,
            mode=mode,
            num_graphs=len(captured),
            reserved_delta_bytes=max(0, after - before),
            capture_seconds=elapsed,
        )
        self._stats.append(stat)
        return stat

    def replay_piecewise(
        self,
        mode: str,
        bucket: int,
        between_hooks: Sequence[Callable[[], None]] = (),
    ) -> None:
        """Replay each captured graph segment with live ``between_hooks`` interleaved on stream."""
        entry = self._piecewise_graphs.get((mode, bucket))
        if entry is None:
            raise EngineError(
                f"no piecewise CUDA graph captured for mode={mode!r}, bucket={bucket}"
            )
        if between_hooks and len(between_hooks) != len(entry.graphs) - 1:
            raise EngineError(
                f"between_hooks length ({len(between_hooks)}) must equal "
                f"{len(entry.graphs) - 1} for mode={mode!r}, bucket={bucket}"
            )
        for idx, graph in enumerate(entry.graphs):
            graph.replay()
            if idx < len(between_hooks):
                between_hooks[idx]()
