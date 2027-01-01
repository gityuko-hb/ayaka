"""Attention for a prompt that is too long for one GPU: every rank keeps a part of it.

The prompt is cut into twice as many chunks as there are ranks, and rank ``r`` takes the ``r``-th
chunk from the start and the ``r``-th from the end. A row attends to everything before it, so the
late chunks cost more than the early ones; taken in such pairs they cost every rank the same.

In a prefill each rank runs the model on the rows of its own two chunks. In every attention layer
the keys and values go once around the ring: a rank attends to the part it has while the next one is
on its way. The softmax stays unfinished until the last part, so no rank ever holds more than two
parts. Afterwards a rank keeps its own, and a decode step is run by all ranks alike: each attends to
what it has, and the sums of all of them are joined.

This is the attention of a layer (:class:`~ayaka.ops.attention.ShardedAttention`), which a
:class:`~ayaka.layers.context.ForwardContext` hands to the model. The engine does not use it yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

from ayaka.core.errors import EngineError
from ayaka.core.types import ForwardMode
from ayaka.ops.attention import AttentionMetadata
from ayaka.ops.attention_tiles import attention_partial
from ayaka.ops.backends.cuda import kernels
from ayaka.ops.sealkv_tiered import (
    PartialAttentionState,
    empty_partial,
    finalize_partial,
    merge_partials_fp32,
)
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from ayaka.ops.collectives import CollectiveOps

__all__ = ["RingAttention", "RingLayout"]


@dataclass(frozen=True, slots=True)
class RingLayout:
    """Which tokens of a prompt each rank holds.

    Attributes:
        tokens: Length of the prompt.
        world_size: Ranks in the ring.
        block_size: Tokens per cache block; a chunk is a number of whole blocks.
    """

    tokens: int
    world_size: int
    block_size: int = 16

    def __post_init__(self) -> None:
        require_int(self.tokens, "tokens", minimum=1)
        require_int(self.world_size, "world_size", minimum=1)
        require_int(self.block_size, "block_size", minimum=1)

    @property
    def chunk(self) -> int:
        """Tokens of a chunk. The last chunks may have fewer, or none."""
        return -(-self.tokens // (2 * self.world_size * self.block_size)) * self.block_size

    def spans(self, rank: int) -> tuple[tuple[int, int], tuple[int, int]]:
        """The two chunks of ``rank``, as half-open ranges of positions."""
        if not 0 <= rank < self.world_size:
            raise ValueError(f"rank {rank} out of range [0, {self.world_size})")

        def span(index: int) -> tuple[int, int]:
            return min(index * self.chunk, self.tokens), min((index + 1) * self.chunk, self.tokens)

        return span(rank), span(2 * self.world_size - 1 - rank)

    def positions(self, rank: int) -> list[int]:
        """The positions of the rows that ``rank`` runs the model on, in their order."""
        return [position for start, stop in self.spans(rank) for position in range(start, stop)]


class _Softmax(Protocol):
    """A softmax over tokens that come in parts."""

    def add(self, part: Tensor, start: int, count: int) -> None:
        """The first ``count`` tokens of ``part``, ``[2, blocks, block_size, heads, width]``.

        ``start`` is the position of the first of them.
        """
        ...

    def result(self, group: CollectiveOps | None = None) -> Tensor:
        """The output over all parts, and over those of the other ranks of ``group``."""
        ...


class _TorchSoftmax:
    def __init__(self, q: Tensor, positions: Tensor, scale: float, sinks: Tensor | None) -> None:
        self._q, self._positions, self._scale, self._sinks = q, positions, scale, sinks
        self._parts: list[PartialAttentionState] = []

    def add(self, part: Tensor, start: int, count: int) -> None:
        if not count:
            rows, heads, width = self._q.shape
            self._parts.append(empty_partial(rows, heads, width, device=self._q.device))
            return
        keys, values = (tokens.flatten(0, 1)[:count] for tokens in part)
        position = torch.arange(start, start + count, device=part.device)
        tiles = [(keys, values, position)]
        found = attention_partial(self._q, self._positions, tiles, scale=self._scale)
        self._parts.append(PartialAttentionState(*found))

    def result(self, group: CollectiveOps | None = None) -> Tensor:
        parts = self._parts
        if group is not None and group.world_size > 1:
            joined = merge_partials_fp32(parts)
            every = [group.all_gather(tensor.unsqueeze(0), dim=0) for tensor in joined]
            parts = [PartialAttentionState(*one) for one in zip(*every, strict=True)]
        return finalize_partial(merge_partials_fp32(parts, sinks=self._sinks), dtype=self._q.dtype)


class _NativeSoftmax:
    """The same in native launches, one for each part. The last one also writes the output."""

    def __init__(self, q: Tensor, positions: Tensor, scale: float, sinks: Tensor | None) -> None:
        self._q, self._positions, self._scale, self._sinks = q, positions, scale, sinks
        self._state: Tensor | None = None
        self._waiting: tuple[Tensor, int, int] | None = None

    def add(self, part: Tensor, start: int, count: int) -> None:
        if self._waiting is not None:
            self._launch(finish=False)
        self._waiting = part, start, count

    def _launch(self, *, finish: bool) -> Tensor:
        if self._waiting is None:
            raise EngineError("attention over no tokens at all")
        part, start, count = self._waiting
        out = torch.empty_like(self._q) if finish else self._q
        resume = self._state is not None
        if self._state is None:
            self._state = kernels.ragged_part_state(self._q, part[0])
        kernels.paged_ragged_part(
            self._q,
            part[0],
            part[1],
            count,
            self._positions - start,
            out,
            self._state,
            scale=self._scale,
            sinks=self._sinks,
            resume=resume,
            finish=finish,
        )
        return out

    def result(self, group: CollectiveOps | None = None) -> Tensor:
        if group is None or group.world_size == 1:
            return self._launch(finish=True)
        self._launch(finish=False)
        assert self._state is not None  # noqa: S101  # the launch before made it
        kernels.join_ragged_parts(group.all_gather(self._state.unsqueeze(0), dim=0), self._state)
        assert self._waiting is not None  # noqa: S101  # no launch takes it away
        part, start, _ = self._waiting
        self._waiting = part, start, 0  # no further tokens: only the output is written
        return self._launch(finish=True)


class RingAttention:
    """The attention layers of one rank for one prompt and the tokens generated after it.

    Args:
        group: The ring. Ranks send to the one before them.
        layout: How the prompt is shared out.
        new_tokens: The most tokens that are decoded after it.
    """

    def __init__(self, group: CollectiveOps, layout: RingLayout, *, new_tokens: int = 0) -> None:
        if group.world_size != layout.world_size:
            raise ValueError(f"the layout is for {layout.world_size} ranks, not {group.world_size}")
        self._group = group
        self._layout = layout
        self._new_tokens = require_int(new_tokens, "new_tokens", minimum=0)
        self._prompt: dict[int, Tensor] = {}
        self._tail: dict[int, Tensor] = {}
        self._decoded: dict[int, int] = {}

    def metadata(self, positions: Sequence[int], device: torch.device | str) -> AttentionMetadata:
        """What a forward context needs to know about a step with rows at these positions."""

        def tensor(values: Sequence[int], dtype: torch.dtype = torch.int32) -> Tensor:
            return torch.tensor(values, dtype=dtype, device=device)

        rows = len(positions)
        return AttentionMetadata(
            mode=ForwardMode.DECODE if rows == 1 else ForwardMode.PREFILL,
            block_size=self._layout.block_size,
            rows_per_request=tensor([rows]),
            request_of_row=tensor([0] * rows),
            positions=tensor(positions),
            slot_mapping=tensor([0] * rows, torch.int64),
            kv_lengths=tensor([max(positions, default=-1) + 1]),
            block_table=None,
            plan=None,
        )

    def attend(
        self,
        layer_id: int,
        positions: Tensor,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        scale: float,
        sinks: Tensor | None = None,
    ) -> Tensor:
        """The output for the rows of this rank: its part of the prompt, then one row per step."""
        if layer_id in self._prompt:
            return self._decode(layer_id, positions, q, k, v, scale=scale, sinks=sinks)
        rows = sum(stop - start for start, stop in self._layout.spans(self._group.rank))
        if q.shape[0] != rows:
            raise EngineError(
                f"rank {self._group.rank} holds {rows} tokens of the prompt, got {q.shape[0]}"
            )
        return self._prefill(layer_id, positions, q, k, v, scale=scale, sinks=sinks)

    def _softmax(
        self, q: Tensor, positions: Tensor, scale: float, sinks: Tensor | None, kv_heads: int
    ) -> _Softmax:
        native = q.is_cuda and kernels.covers_ragged_parts(q, kv_heads, self._layout.block_size)
        return (_NativeSoftmax if native else _TorchSoftmax)(q, positions, scale, sinks)

    def _prefill(
        self,
        layer_id: int,
        positions: Tensor,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        scale: float,
        sinks: Tensor | None,
    ) -> Tensor:
        group, layout = self._group, self._layout
        rank, ranks = group.rank, group.world_size
        blocks = layout.chunk // layout.block_size
        mine = k.new_zeros((2, 2 * blocks, layout.block_size, *k.shape[1:]))
        (start, stop), (_, _) = layout.spans(rank)
        early = stop - start
        for tokens, stored in zip((k, v), mine, strict=True):
            slots = stored.flatten(0, 1)
            slots[:early] = tokens[:early]
            slots[layout.chunk : layout.chunk + len(tokens) - early] = tokens[early:]
        self._prompt[layer_id] = mine
        self._decoded[layer_id] = 0

        last = max(stop for _, stop in layout.spans(rank)) - 1  # position this rank looks back from
        softmax = self._softmax(q, positions, scale, sinks, k.shape[1])
        part = mine
        for step in range(ranks):
            # Sent off before the work on it starts: both only read it.
            arrival = (
                group.exchange(part, dst=(rank - 1) % ranks, src=(rank + 1) % ranks)
                if step + 1 < ranks
                else None
            )
            for half, (start, stop) in enumerate(layout.spans((rank + step) % ranks)):
                if start < stop and start <= last and len(q):
                    softmax.add(part[:, half * blocks : (half + 1) * blocks], start, stop - start)
            if arrival is not None:
                part = arrival()
        return softmax.result() if len(q) else q

    def _decode(
        self,
        layer_id: int,
        positions: Tensor,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        scale: float,
        sinks: Tensor | None,
    ) -> Tensor:
        """One new row, the same on every rank. Its key and value go to one of them."""
        group, layout = self._group, self._layout
        index = self._decoded[layer_id]
        if q.shape[0] != 1 or index >= self._new_tokens:
            raise EngineError(
                f"a step after the prompt has one row, and there are {self._new_tokens} of them at "
                f"most; got {q.shape[0]} rows in step {index}"
            )
        self._decoded[layer_id] = index + 1
        size = layout.block_size
        tail = self._tail.get(layer_id)
        if tail is None:
            blocks = -(-self._new_tokens // (size * group.world_size))
            tail = self._tail[layer_id] = k.new_zeros((2, blocks, size, *k.shape[1:]))
        # Whole blocks go to one rank after the other.
        turn, rank = index // size // group.world_size, index // size % group.world_size
        if rank == group.rank:
            tail[0, turn, index % size] = k[0]
            tail[1, turn, index % size] = v[0]
        stored = turn * size + (
            size if group.rank < rank else index % size + 1 if group.rank == rank else 0
        )

        softmax = self._softmax(q, positions, scale, sinks, k.shape[1])
        blocks = layout.chunk // size
        mine = self._prompt[layer_id]
        for half, (start, stop) in enumerate(layout.spans(group.rank)):
            if start < stop or half == 0:  # a rank without tokens takes part with an empty sum
                softmax.add(mine[:, half * blocks : (half + 1) * blocks], start, stop - start)
        if stored:
            softmax.add(tail, 0, stored)
        return softmax.result(group)
