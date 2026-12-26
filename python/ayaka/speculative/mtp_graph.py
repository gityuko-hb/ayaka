"""The draft chain of a multi-token-prediction layer, replayed through CUDA graphs.

After a verify step the layer reads the committed rows and drafts a token, then reads its own draft
and drafts the next one, ``depth`` times. Every draft stays on the device until the last one is
drawn, so the whole chain is one replay and one read, whatever its depth. The read waits until the
drafts are asked for: the host closes the step while the device still draws them. With paged
experts the chain is cut at every routing, like a decode step
(:class:`~ayaka.utils.split_graph.SplitGraph`).

This module imports torch.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import torch

from ayaka.layers.context import ForwardContext
from ayaka.utils.gc_control import paused_gc
from ayaka.utils.split_graph import SplitGraph

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from ayaka.memory.expert_pool import PagedExpertPool
    from ayaka.ops.attention import AttentionMetadata, AttentionOps
    from ayaka.ops.kvcache import KVBuffers

__all__ = ["MTPDraftGraphs"]

logger = logging.getLogger(__name__)

_WARMUP_RUNS = 2


class MTPDraftGraphs:
    """Captured draft chains for steps of a few requests.

    Args:
        layer: The prediction layer, ``(embeddings, hidden, context) -> hidden``.
        embed: Maps token ids on the device to embeddings; graph-safe.
        draft_logits: Maps hidden rows to the logits the drafts are taken from.
        attention: The attention ops the layer runs.
        kv_buffers: The cache of the prediction layer.
        depth: Tokens drafted per request.
        max_requests: Most requests of one step. Chains are captured for one and for that many.
        max_blocks: Entries of one request's block table.
        paged: The pool that holds the layer's experts, or ``None``.
        row_limit: Most rows of one forward whose experts fit that pool, ``None`` for no limit.
        pool: The CUDA graph memory pool.
    """

    def __init__(
        self,
        layer: Callable[[torch.Tensor, torch.Tensor, ForwardContext], torch.Tensor],
        embed: Callable[[torch.Tensor], torch.Tensor],
        draft_logits: Callable[[torch.Tensor], torch.Tensor],
        *,
        attention: AttentionOps,
        kv_buffers: Mapping[int, KVBuffers],
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device,
        block_size: int,
        depth: int,
        max_requests: int,
        max_blocks: int,
        paged: PagedExpertPool | None,
        row_limit: int | None,
        pool: Any,
    ) -> None:
        self._layer = layer
        self._embed = embed
        self._draft_logits = draft_logits
        self._attention = attention
        self._kv_buffers = dict(kv_buffers)
        self._device = device
        self._block_size = block_size
        self._depth = depth
        self._max_blocks = max_blocks
        self._paged = paged
        self._pool = pool
        self._side = torch.cuda.Stream(device)
        widest = max_requests * (1 + depth)
        # A window of one request has 1 to depth + 1 committed rows. Steps of more requests are
        # padded up to the next power of two.
        self._shapes = [(1, rows) for rows in range(1, 2 + depth)]
        if max_requests > 1:
            rows = 2
            while rows < 2 * widest:
                self._shapes.append((max_requests, min(rows, widest)))
                rows *= 2
        if row_limit is not None:
            self._shapes = [shape for shape in self._shapes if max(shape) <= row_limit]
        self._hidden = torch.zeros((widest, hidden_size), dtype=dtype, device=device)
        self._drafts = torch.zeros((depth, max_requests), dtype=torch.int64, device=device)
        self._drafts_host = torch.zeros((depth, max_requests), dtype=torch.int64, pin_memory=True)
        # The committed tokens, then the last committed row of each request.
        self._ids = torch.zeros(widest + max_requests, dtype=torch.int64, device=device)
        self._ids_host = torch.zeros(widest + max_requests, dtype=torch.int64, pin_memory=True)
        self._widest = widest
        self._metas: dict[tuple[int, int], AttentionMetadata] = {}
        self._later: dict[int, tuple[AttentionMetadata, ...]] = {}
        self._graphs: dict[tuple[int, int], torch.cuda.CUDAGraph | SplitGraph] = {}
        self._drawn = torch.cuda.Event()
        self._usable: list[int] = []

    def capture(self) -> None:
        """Capture every chain; one that does not fit the memory is left out."""
        for requests, rows in reversed(self._shapes):
            try:
                self._capture_shape(requests, rows)
            except torch.cuda.OutOfMemoryError as exc:
                self._metas.pop((requests, rows), None)
                torch.cuda.empty_cache()
                logger.warning("no captured draft chain for %d rows: %s", rows, exc)

    def shape_for(self, requests: int, rows: int) -> tuple[int, int] | None:
        """The smallest captured ``(requests, rows)`` that holds a step, or ``None``."""
        compatible = getattr(self._attention, "decode_bucket_compatible", None)
        fitting = [
            shape
            for shape in self._graphs
            if shape[0] >= requests
            and shape[1] >= rows
            and (compatible is None or compatible(requests, shape[0]))
        ]
        return min(fitting, default=None)

    def run(
        self,
        shape: tuple[int, int],
        hidden: torch.Tensor,
        tokens: Sequence[int],
        rows_per_request: Sequence[int],
        kv_lengths: Sequence[int],
        block_rows: torch.Tensor,
    ) -> None:
        """Start drafting after the committed rows of each request; :meth:`read` has the drafts.

        Args:
            shape: What :meth:`shape_for` returned for this step.
            hidden: ``[rows, hidden]``, the target's hidden state of every committed row.
            tokens: The token that follows each of these rows.
            rows_per_request: Committed rows per request.
            kv_lengths: Tokens in the cache of each request, the committed rows included.
            block_rows: The block table of each request, ``int32`` on the host.
        """
        requests, bucket = shape
        count, total = len(rows_per_request), len(tokens)
        ids = self._ids_host.numpy()
        ids[:total] = tokens
        ids[total : self._widest] = 0
        ids[self._widest :] = 0
        last = -1
        for index, rows in enumerate(rows_per_request):
            last += rows
            ids[self._widest + index] = last
        self._ids.copy_(self._ids_host, non_blocking=True)
        self._hidden[:total].copy_(hidden, non_blocking=True)

        table = torch.zeros((requests + 1, self._max_blocks), dtype=torch.int32)
        columns = min(int(block_rows.shape[1]), self._max_blocks)
        table[:count, :columns] = block_rows[:, :columns]
        rows = torch.zeros(requests + 1, dtype=torch.int32)
        rows[:count] = torch.tensor(rows_per_request, dtype=torch.int32)
        rows[requests] = bucket - total
        lengths = torch.zeros(requests + 1, dtype=torch.int32)
        lengths[:count] = torch.tensor(kv_lengths, dtype=torch.int32)
        self._attention.update_verify_graph_metadata(self._metas[shape], rows, lengths, table)
        usable = [self._drafts_for(length, table[i]) for i, length in enumerate(kv_lengths)]
        for step, meta in enumerate(self._later[requests], start=1):
            ahead = torch.zeros(requests, dtype=torch.int32)
            for index, length in enumerate(kv_lengths):
                ahead[index] = length + step if step < usable[index] else 0  # 0: padding
            self._attention.update_graph_metadata(meta, ahead, table[:requests])
        if self._paged is not None:
            self._paged.graph_rows = total
        self._graphs[shape].replay()
        self._drafts_host.copy_(self._drafts, non_blocking=True)
        self._drawn.record()
        self._usable = usable

    def read(self) -> list[tuple[int, ...]]:
        """The drafts of each request of the last :meth:`run`.

        A chain ends early where the request has no cache block for the next draft.
        """
        self._drawn.synchronize()
        drafts = self._drafts_host.numpy()
        return [
            tuple(int(token) for token in drafts[:usable, index])
            for index, usable in enumerate(self._usable)
        ]

    def _drafts_for(self, length: int, blocks: torch.Tensor) -> int:
        """Drafts a request can take: each but the last is written behind its ``length`` tokens."""
        for step in range(1, self._depth):
            block = (length + step - 1) // self._block_size
            if block >= self._max_blocks or int(blocks[block]) <= 0:
                return step
        return self._depth

    def _capture_shape(self, requests: int, rows: int) -> None:
        attention, blocks = self._attention, self._max_blocks
        meta = attention.verify_graph_metadata(
            rows, requests + 1, blocks, self._block_size, self._device
        )
        if requests not in self._later:
            self._later[requests] = tuple(
                attention.graph_metadata(requests, blocks, self._block_size, self._device)
                for _ in range(1, self._depth)
            )
        later = self._later[requests]
        table = torch.zeros((requests + 1, blocks), dtype=torch.int32)
        counts = torch.zeros(requests + 1, dtype=torch.int32)
        counts[requests] = rows
        lengths = torch.zeros(requests + 1, dtype=torch.int32)
        attention.update_verify_graph_metadata(meta, counts, lengths, table)
        for step in later:
            attention.update_graph_metadata(step, lengths[:requests], table[:requests])
        first = ForwardContext(attention=meta, kv_buffers=self._kv_buffers)
        following = [ForwardContext(attention=m, kv_buffers=self._kv_buffers) for m in later]
        hidden, ids = self._hidden[:rows], self._ids[:rows]
        ends = self._ids[self._widest : self._widest + requests]
        drafts = self._drafts[:, :requests]

        def body() -> None:
            state = self._layer(self._embed(ids), hidden, first).index_select(0, ends)
            token = torch.argmax(self._draft_logits(state), dim=-1)
            drafts[0].copy_(token)
            for index, context in enumerate(following, start=1):
                state = self._layer(self._embed(token), state, context)
                token = torch.argmax(self._draft_logits(state), dim=-1)
                drafts[index].copy_(token)

        self._ids.zero_()
        self._metas[requests, rows] = meta
        self._graphs[requests, rows] = self._capture_body(body, rows)

    def _capture_body(
        self, body: Callable[[], None], rows: int
    ) -> torch.cuda.CUDAGraph | SplitGraph:
        paged = self._paged
        if paged is None:
            self._warm_up(body)
            graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), paused_gc(), torch.cuda.graph(graph, pool=self._pool):
                body()
            return graph
        steps = SplitGraph(self._pool)
        paged.graph_split, paged.graph_rows = steps.split, rows
        try:
            self._warm_up(body)
            with torch.inference_mode():
                steps.capture(body)
        finally:
            paged.graph_split = None
        steps.fuse(paged.native_replay)
        return steps

    def _warm_up(self, body: Callable[[], None]) -> None:
        self._side.wait_stream(torch.cuda.current_stream(self._device))
        with torch.inference_mode(), torch.cuda.stream(self._side):
            for _ in range(_WARMUP_RUNS):
                body()
        torch.cuda.current_stream(self._device).wait_stream(self._side)
        torch.cuda.synchronize(self._device)
