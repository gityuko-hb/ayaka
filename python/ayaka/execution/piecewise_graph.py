"""Shared-pool CUDA Graph segments with live hooks for ragged attention."""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

import torch

from ayaka.core.errors import ConfigError, EngineError
from ayaka.utils.gc_control import paused_gc

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ayaka.layers.context import ForwardContext

__all__ = [
    "PiecewiseBucketStats",
    "PiecewiseDecoder",
    "PiecewiseGraphRunner",
    "PiecewiseSegment",
]


class _PiecewiseBlock(Protocol):
    input_layernorm: Any
    attn: Any
    post_attention_layernorm: Any
    mlp: Any


class _PiecewiseModel(Protocol):
    config: Any
    compute_dtype: Any
    embed_tokens: Any
    norm: Any
    layers: Any

    def decoder_blocks(self) -> tuple[_PiecewiseBlock, ...]: ...
    def __call__(self, token_ids: torch.Tensor, context: ForwardContext) -> torch.Tensor: ...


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

    Buckets captured on demand reuse transient allocations on a single stream.
    Callers must keep live inter-segment outputs outside that scratch pool.
    """

    def __init__(self, *, device: torch.device | str) -> None:
        self._device = torch.device(device)
        if self._device.type != "cuda":
            raise ConfigError(
                "execution.piecewise_graph",
                "GRAPH_NEEDS_CUDA",
                f"PiecewiseGraphRunner requires a CUDA device, got {self._device}",
            )
        with torch.cuda.device(self._device):
            self._scratch = torch.cuda.MemPool()
            self._capture_stream = torch.cuda.Stream(device=self._device)
        self._pool: Any = self._scratch.id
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

        # Prime the same allocator pool and stream used by the actual captures.
        # Hooks stay outside the pool because their outputs can outlive a segment.
        with torch.cuda.stream(self._capture_stream):
            for _ in range(_WARMUP_STEPS):
                for idx, seg in enumerate(segments):
                    with torch.cuda.use_mem_pool(self._scratch, device=self._capture_stream.device):
                        seg.fn()
                    if idx < len(between_hooks):
                        between_hooks[idx]()
        torch.cuda.synchronize(self._device)

        captured: list[Any] = []
        with paused_gc():
            for seg in segments:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._pool, stream=self._capture_stream):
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


class PiecewiseDecoder:
    """Universal piecewise decoder for Llama, Qwen2, Qwen3, and hybrid Qwen3.5/3.6 models.

    All attention (full, sliding, and GDN linear) and KV/state writes run as live hooks between
    captured CUDA Graph MLP/norm segments. Persistent activation buffers live outside the private
    graph pool. Warmup and capture never touch KV or recurrent state.
    """

    def __init__(self, model: _PiecewiseModel, max_rows: int, device: torch.device) -> None:
        self.model = model
        self.blocks = model.decoder_blocks()
        self.runner = PiecewiseGraphRunner(device=device)
        self.tokens = torch.zeros(max_rows, dtype=torch.long, device=device)
        self.hidden = torch.zeros(
            (max_rows, model.config.hidden_size),
            dtype=model.compute_dtype.torch_dtype,
            device=device,
        )
        self.residual = torch.zeros_like(self.hidden)
        self.replays = 0

    def capture_up_to(self, rows: int) -> int:
        """Capture every bucket of up to ``rows`` rows now, and return how many there are.

        A bucket is otherwise captured by the first step that needs it, which then takes several
        times as long as the ones after it.
        """
        captured = 0
        bucket = 1
        while bucket <= min(rows, self.tokens.numel()):
            if not self.runner.has_piecewise("mixed", bucket):
                with torch.inference_mode():
                    self._capture(bucket)
            captured += 1
            bucket *= 2
        return captured

    def _capture(self, bucket: int) -> None:
        h = self.hidden[:bucket]
        r = self.residual[:bucket]
        layers = self.blocks

        def start() -> None:
            r.copy_(self.model.embed_tokens(self.tokens[:bucket]))
            h.copy_(layers[0].input_layernorm(r))

        def after(index: int) -> None:
            block = layers[index]
            block.post_attention_layernorm.fused_add(h, r)
            h.copy_(block.mlp(h))
            if index + 1 < len(layers):
                layers[index + 1].input_layernorm.fused_add(h, r)
            else:
                self.model.norm.fused_add(h, r)

        segments = [PiecewiseSegment("embed", start)]
        segments.extend(PiecewiseSegment(f"mlp.{i}", partial(after, i)) for i in range(len(layers)))
        self.runner.capture_piecewise("mixed", bucket, segments)

    def forward(self, ids: torch.Tensor, context: ForwardContext) -> torch.Tensor:
        n = ids.numel()
        if n == 0:
            return self.hidden[:0].clone()
        if n > self.tokens.numel():
            return self.model(ids, context)
        bucket = min(1 << (n - 1).bit_length(), self.tokens.numel())
        if not self.runner.has_piecewise("mixed", bucket):
            self._capture(bucket)
        self.tokens[:n].copy_(ids)
        self.tokens[n:bucket].zero_()

        def attention(index: int) -> None:
            active = self.hidden[:n]
            active.copy_(self.blocks[index].attn(active, context))

        self.runner.replay_piecewise(
            "mixed", bucket, tuple(partial(attention, i) for i in range(len(self.model.layers)))
        )
        self.replays += 1
        return self.hidden[:n].clone()
