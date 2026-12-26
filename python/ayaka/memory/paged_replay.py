"""A captured step with paged experts, replayed by one native call.

Between two graphs of such a step the host reads which experts a layer routed to, gives each a slot
and copies the missing ones. :class:`PagedReplay` does that for the whole step in C++
(``csrc/ops/paged_replay.cc``), without the interpreter between the graphs.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ayaka.memory import _native_paged_pool as native

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

__all__ = [
    "HostRoutes",
    "MonoStage",
    "MonolithicReplay",
    "PagedReplay",
    "PagedReplayStats",
    "PagedStage",
]


@dataclass(frozen=True, slots=True)
class HostRoutes:
    """Pinned memory through which the host evaluates routes for a graph that is already running.

    One set serves every layer of a step: a layer's graph has read it before the next one writes.

    Attributes:
        rows: ``[rows, hidden]`` BF16, what the experts read, written by the graph before the cut.
        values: ``[rows * top_k, hidden]`` BF16, what the host computed.
        ready: ``[rows * top_k]`` ``int32``, set once the value is there.
    """

    rows: torch.Tensor
    values: torch.Tensor
    ready: torch.Tensor


@dataclass(frozen=True, slots=True)
class PagedStage:
    """The host work between two graphs: one layer's experts.

    Attributes:
        layer: The layer of the pool.
        rows: Rows the graphs were captured for.
        top_k: Experts per row.
        routed: Pinned ``[rows * top_k]`` expert ids, written by the graph before the cut.
        chosen: Pinned ``[rows * top_k]`` slots, read by the graph after it. With ``host`` as many
            marks follow, 1 for a route that the host evaluates.
        hints: Pinned ``[stages, rows, k]`` experts the next layers may need, best first, written
            by the graph before the cut; ``None`` without hints.
        host_slab: Every expert of the layer in pinned memory.
        host: Where the host evaluates missing experts, or ``None`` when they are always copied.
    """

    layer: int
    rows: int
    top_k: int
    routed: torch.Tensor
    chosen: torch.Tensor
    hints: torch.Tensor | None
    host_slab: torch.Tensor | None
    host: HostRoutes | None = None
    host_slabs: torch.Tensor | None = None
    host_slab_owners: tuple[torch.Tensor, ...] = ()


@dataclass(frozen=True, slots=True)
class PagedReplayStats:
    """What the native replays of a pool have done.

    Attributes:
        runs: Steps replayed.
        wait_seconds: Time spent waiting for routed ids: the device was working.
        host_seconds: Time from routed ids to the launch of the next graph.
        stalls: Layers whose experts were still being copied when they were needed.
        prefetched: Experts copied ahead of their layer.
        used: Of these, how many their layer then asked for.
        late: Of the used ones, how many had not arrived yet.
        wasted: Experts copied ahead and evicted without a use.
        host_experts: Missing experts that the host evaluated.
        compute_seconds: Time the host spent on them.
        admitted: Of these, how many were copied to the device afterwards.
    """

    runs: int = 0
    wait_seconds: float = 0.0
    host_seconds: float = 0.0
    stalls: int = 0
    prefetched: int = 0
    used: int = 0
    late: int = 0
    wasted: int = 0
    host_experts: int = 0
    compute_seconds: float = 0.0
    admitted: int = 0


class PagedReplay:
    """Launches the graphs of ``stages`` and stages their experts; the last graph is not among them.

    Args:
        dma: The native copy queue of the pool.
        graphs: The graph that routes each stage, in launch order.
        stages: One per graph.

    Raises:
        RuntimeError: If the native replay cannot be created.
    """

    def __init__(
        self, dma: int, graphs: Sequence[torch.cuda.CUDAGraph], stages: Sequence[PagedStage]
    ) -> None:
        # The native side keeps raw pointers into these.
        self._owners = (tuple(graphs), tuple(stages))
        self._handle = native.paged_replay_create(
            dma,
            [_native_stage(stage, graph) for graph, stage in zip(graphs, stages, strict=True)],
        )
        if self._handle is None:
            raise RuntimeError("the native replay refused the captured step")

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._handle = None
            with contextlib.suppress(Exception):
                native.paged_replay_destroy(handle)

    def run(self, rows: int, stream: torch.cuda.Stream) -> None:
        """Replay every stage; on return ``stream`` is ready for the step's last graph.

        Args:
            rows: Rows of the step; the captured rows after them are padding.
            stream: The compute stream.
        """
        if self._handle is None:
            raise RuntimeError("the native replay was released")
        status = native.paged_replay_run(self._handle, rows, stream_ptr=int(stream.cuda_stream))
        if status == -2:
            raise ValueError("a routed expert id is outside the layer")
        if status == -3:
            raise RuntimeError("insufficient unpinned expert slots")
        if status != 0:
            raise RuntimeError(f"native replay of paged experts failed with status {status}")


@dataclass(frozen=True, slots=True)
class MonoStage:
    """One MoE layer inside a monolithic 1-CUDA-graph paged replay."""

    layer: int
    rows: int
    top_k: int
    mode: int
    doorbell: torch.Tensor
    routed: torch.Tensor
    ready: torch.Tensor
    chosen: torch.Tensor | None = None
    updates: torch.Tensor | None = None
    host: HostRoutes | None = None
    host_slab: torch.Tensor | None = None
    host_slabs: torch.Tensor | None = None
    host_slab_owners: tuple[torch.Tensor, ...] = ()


class MonolithicReplay:
    """Replays an entire decode/verify step as one CUDA graph with zero host sync on cache hit."""

    def __init__(
        self,
        dma: int,
        graph: torch.cuda.CUDAGraph,
        hdr_pinned: torch.Tensor,
        d_key_to_slot: torch.Tensor,
        d_step_counters: torch.Tensor,
        d_gpu_hits: torch.Tensor | None,
        h_gpu_hits_pinned: torch.Tensor | None,
        stages: Sequence[MonoStage],
    ) -> None:
        self._owners = (
            graph,
            hdr_pinned,
            d_key_to_slot,
            d_step_counters,
            d_gpu_hits,
            h_gpu_hits_pinned,
            tuple(stages),
        )
        self._handle = native.mono_replay_create(
            dma,
            graph.raw_cuda_graph_exec(),
            hdr_pinned,
            d_key_to_slot,
            d_gpu_hits,
            h_gpu_hits_pinned,
            [_native_mono_stage(stage) for stage in stages],
        )
        if self._handle is None:
            raise RuntimeError("the monolithic replay refused the captured step")

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._handle = None
            with contextlib.suppress(Exception):
                native.mono_replay_destroy(handle)

    def run(self, rows: int, stream: torch.cuda.Stream) -> None:
        """Launch the single captured graph and service only missed layers on host."""
        if self._handle is None:
            raise RuntimeError("the monolithic replay was released")
        status = native.mono_replay_run(self._handle, rows, stream_ptr=int(stream.cuda_stream))
        if status == -2:
            raise ValueError("a routed expert id is outside the layer")
        if status == -3:
            raise RuntimeError("insufficient unpinned expert slots")
        if status != 0:
            raise RuntimeError(f"monolithic replay of paged experts failed with status {status}")


def _native_mono_stage(stage: MonoStage) -> native.NativeMonoStage:
    host = stage.host
    return native.NativeMonoStage(
        layer=stage.layer,
        rows=stage.rows,
        top_k=stage.top_k,
        mode=stage.mode,
        doorbell=stage.doorbell.data_ptr(),
        routed=stage.routed.data_ptr(),
        chosen=None if stage.chosen is None else stage.chosen.data_ptr(),
        updates=None if stage.updates is None else stage.updates.data_ptr(),
        ready=stage.ready.data_ptr(),
        x=None if host is None else host.rows.data_ptr(),
        values=None if host is None else host.values.data_ptr(),
        host_slab=None if stage.host_slab is None else stage.host_slab.data_ptr(),
        host_slabs=None if stage.host_slabs is None else stage.host_slabs.data_ptr(),
    )


def _native_stage(stage: PagedStage, graph: torch.cuda.CUDAGraph) -> native.NativeStage:
    hints, host = stage.hints, stage.host
    return native.NativeStage(
        layer=stage.layer,
        rows=stage.rows,
        top_k=stage.top_k,
        hint_stages=0 if hints is None else int(hints.shape[0]),
        hint_k=0 if hints is None else int(hints.shape[2]),
        reserved=0,
        routed=stage.routed.data_ptr(),
        chosen=stage.chosen.data_ptr(),
        hints=None if hints is None else hints.data_ptr(),
        host_slab=None if stage.host_slab is None else stage.host_slab.data_ptr(),
        graph=graph.raw_cuda_graph_exec(),
        x=None if host is None else host.rows.data_ptr(),
        values=None if host is None else host.values.data_ptr(),
        ready=None if host is None else host.ready.data_ptr(),
        host_slabs=None if stage.host_slabs is None else stage.host_slabs.data_ptr(),
    )
