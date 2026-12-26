"""The delayed commit of a verify window, captured as one CUDA graph.

A verify step leaves the recurrent state as it is and keeps what each row would change
(:class:`~ayaka.kvcache.state_verify.LinearVerifyScratch`). Once the accepted rows are known, their
changes are applied before the next step: two kernels per recurrent layer, which this graph launches
at once.

This module imports torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from ayaka.utils.gc_control import paused_gc

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ayaka.kvcache.state_verify import LinearVerifyScratch
    from ayaka.ops.linear_attention import LinearAttentionOps, RecurrentStateBuffers

__all__ = ["StateCommitGraph"]


class StateCommitGraph:
    """Applies the pending commits of ``scratch`` to every recurrent layer in one launch.

    Args:
        scratch: The verify scratch whose buffers the captured kernels read.
        ops: The linear-attention ops; their commit must be graph-safe.
        state_buffers: The recurrent state of each layer, by layer id.
        max_requests: Most windows of one verify step.
        max_rows: Widest window to serve; a wider one is left to the caller.
        pool: The CUDA graph memory pool.
    """

    def __init__(
        self,
        scratch: LinearVerifyScratch,
        ops: LinearAttentionOps,
        state_buffers: Mapping[int, RecurrentStateBuffers],
        *,
        max_requests: int,
        max_rows: int,
        device: torch.device,
        pool: Any,
    ) -> None:
        self._scratch = scratch
        self._max_requests = max_requests
        self._max_rows = max_rows
        # Slots, counts and rows of every window in one buffer, so staging is one copy.
        size = max_requests * (2 + max_rows)
        self._host = torch.zeros(size, dtype=torch.int32, pin_memory=True)
        self._device = torch.zeros(size, dtype=torch.int32, device=device)
        slots = self._device[:max_requests]
        counts = self._device[max_requests : 2 * max_requests]
        rows = self._device[2 * max_requests :].view(max_requests, max_rows)
        self._graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), paused_gc(), torch.cuda.graph(self._graph, pool=pool):
            for layer_id, state in state_buffers.items():
                scratch.commit_layer(layer_id, ops, state, slots, counts, rows)

    def replay(self) -> bool:
        """Queue every pending commit and forget it.

        The staging memory is reused by the next call, so the device must have finished the verify
        step that follows one call before the next: reading its sampled tokens ensures that.

        Returns:
            ``False``, with nothing queued, if a window is wider than the graph serves.
        """
        pending = self._scratch.pending
        widest = max((len(commit.accepted_rows) for commit in pending), default=0)
        if len(pending) > self._max_requests or widest > self._max_rows:
            return False
        if not pending:
            return True
        count = self._max_requests
        staged = self._host.numpy()
        staged[: 2 * count] = 0
        rows = staged[2 * count :].reshape(count, self._max_rows)
        for index, commit in enumerate(pending):
            accepted = commit.accepted_rows
            staged[index] = commit.state_slot
            staged[count + index] = len(accepted)
            rows[index, : len(accepted)] = np.asarray(accepted, dtype=np.int32)
        self._device.copy_(self._host, non_blocking=True)
        self._graph.replay()
        self._scratch.discard_all()
        return True
