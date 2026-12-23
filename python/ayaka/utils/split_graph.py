"""A step captured as several CUDA graphs with host work between them.

A CUDA graph cannot wait for a value to reach the host and act on it. A step that needs that in a
few places is captured as a sequence of graphs instead: the code being captured calls
:meth:`SplitGraph.split` where the host has to act, which ends the current graph, remembers the
host work and starts the next graph. :meth:`SplitGraph.replay` launches the graphs in the same
order and does the host work between them.

This module imports torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from ayaka.utils.gc_control import paused_gc

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["SplitGraph"]


class SplitGraph:
    """CUDA graphs of one step, in launch order, and the host work between them.

    All the graphs allocate from one memory pool. A tensor made before a split may be read after
    it: the graphs always replay in the order they were captured, so its memory is reused only by
    work that was captured after its last use.

    Args:
        pool: The CUDA graph memory pool of every graph.
    """

    def __init__(self, pool: Any) -> None:
        self._pool = pool
        self._graphs: list[torch.cuda.CUDAGraph] = []
        self._between: list[Callable[[], None]] = []
        self._capture: Any = None

    @property
    def num_graphs(self) -> int:
        """How many graphs one replay launches."""
        return len(self._graphs)

    def capture(self, body: Callable[[], None]) -> None:
        """Capture ``body``, cut wherever it calls :meth:`split`."""
        with paused_gc():
            self._begin()
            try:
                body()
            finally:
                self._end()

    def split(self, host_work: Callable[[], None]) -> None:
        """Do ``host_work`` now in an eager run, or at this point of every replay in a capture."""
        if self._capture is None:
            host_work()
            return
        self._end()
        self._between.append(host_work)
        self._begin()

    def replay(self) -> None:
        """Launch the graphs in order on the current stream, with the host work between them."""
        self._graphs[0].replay()
        for host_work, graph in zip(self._between, self._graphs[1:], strict=True):
            host_work()
            graph.replay()

    def _begin(self) -> None:
        graph = torch.cuda.CUDAGraph()
        context = torch.cuda.graph(graph, pool=self._pool)
        context.__enter__()
        self._graphs.append(graph)
        self._capture = context

    def _end(self) -> None:
        context, self._capture = self._capture, None
        if context is not None:
            context.__exit__(None, None, None)
