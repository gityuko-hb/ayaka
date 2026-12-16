"""One bounded cache of immutable host experts shared by equal-shaped MoE layers."""

from __future__ import annotations

from collections import OrderedDict
from itertools import batched
from typing import TYPE_CHECKING, Literal

import torch

from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["ExpertPool"]


class ExpertPool:
    """Eager decode cache for stacked SiLU experts, owned by one runner and stream.

    Each layer supplies its own stable key and CPU views of its immutable parameters.
    A consumer must finish enqueueing reads of a yielded batch before requesting the next.
    Optional LFU counts uses since each expert became resident, breaking ties
    by recency. A group being staged keeps its slots until it has been consumed.
    Counters count distinct (layer, expert) requests per routing step, including warm hits.
    """

    def __init__(
        self,
        slots: int,
        hidden_size: int,
        intermediate_size: int,
        *,
        dtype: torch.dtype,
        device: torch.device | str,
        eviction: Literal["lru", "lfu"] = "lru",
    ) -> None:
        if eviction not in ("lru", "lfu"):
            raise ValueError("eviction must be lru or lfu")
        self._eviction = eviction
        self._frequency: dict[tuple[object, int], int] = {}
        self.capacity = require_int(slots, "slots", minimum=1)
        self.hidden_size = require_int(hidden_size, "hidden_size", minimum=1)
        self.intermediate_size = require_int(intermediate_size, "intermediate_size", minimum=1)
        self.gate_up = torch.empty(
            slots, 2 * intermediate_size, hidden_size, dtype=dtype, device=device
        )
        self.down = torch.empty(slots, hidden_size, intermediate_size, dtype=dtype, device=device)
        self.bytes_per_slot = (self.gate_up.nbytes + self.down.nbytes) // slots
        self._lru: OrderedDict[tuple[object, int], int] = OrderedDict()
        self._stream = (
            torch.cuda.current_stream(self.gate_up.device) if self.gate_up.is_cuda else None
        )
        self.hits = 0
        self.misses = 0

    @property
    def uploaded_bytes(self) -> int:
        """Expert weight payload copied into slots, excluding routing metadata."""
        return self.misses * self.bytes_per_slot

    def clear(self) -> None:
        """Invalidate every slot after reloading weights and restart accounting."""
        self._lru.clear()
        self._frequency.clear()
        self.hits = self.misses = 0

    def _upload(
        self,
        key: tuple[object, int],
        gate_up: torch.Tensor,
        down: torch.Tensor,
        protected: set[int] | None,
    ) -> int:
        if len(self._lru) == self.capacity:
            if self._eviction == "lfu":
                candidates = (
                    resident
                    for resident in self._lru
                    if protected is None or resident[0] != key[0] or resident[1] not in protected
                )
                victim = min(candidates, key=self._frequency.__getitem__)
                slot = self._lru.pop(victim)
                del self._frequency[victim]
            else:
                _, slot = self._lru.popitem(last=False)
        else:
            slot = len(self._lru)
        expert = key[1]
        try:
            self.gate_up[slot].copy_(gate_up[expert], non_blocking=True)
            self.down[slot].copy_(down[expert], non_blocking=True)
        except RuntimeError:
            # A failed second copy must never leave a partial slot or a hole in the free list.
            self.clear()
            raise
        self._lru[key] = slot
        if self._eviction == "lfu":
            self._frequency[key] = 1
        self.misses += 1
        return slot

    def batches(
        self, layer: object, gate_up: torch.Tensor, down: torch.Tensor, ids: torch.Tensor
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield flat route positions and matching device slots, hits before misses.

        Reading the router IDs is the only device-to-host barrier. Reusing a slot is safe
        because copies and products are enqueued on the same stream in yield order.
        """
        if self._stream is not None:
            if torch.cuda.current_stream(self.gate_up.device) != self._stream:
                raise RuntimeError("expert pool must run on its owning CUDA stream")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("eager expert offload cannot run inside a captured graph")
        if ids.device != self.gate_up.device or ids.dtype != torch.int32 or ids.ndim != 2:
            raise ValueError("expected int32 [rows, k] router IDs on the pool device")
        if (
            gate_up.device.type != "cpu"
            or down.device.type != "cpu"
            or gate_up.dtype != self.gate_up.dtype
            or down.dtype != self.down.dtype
            or gate_up.shape[1:] != self.gate_up.shape[1:]
            or down.shape != (gate_up.shape[0], *self.down.shape[1:])
        ):
            raise ValueError("host expert layout does not match the pool")

        # Preserve the router's order even when a batch uses the same expert many times.
        positions: dict[int, list[int]] = {}
        routed: list[int] = ids.flatten().cpu().numpy().tolist()
        for index, expert in enumerate(routed):
            if not 0 <= expert < gate_up.shape[0]:
                raise ValueError("expert ID outside the host store")
            positions.setdefault(expert, []).append(index)

        hits: list[int] = []
        misses: list[int] = []
        for expert in positions:
            key = (layer, expert)
            if key in self._lru:
                self._lru.move_to_end(key)
                if self._eviction == "lfu":
                    self._frequency[key] += 1
                hits.append(expert)
            else:
                misses.append(expert)
        self.hits += len(hits)

        def routes(experts: list[int] | tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
            indices: list[int] = []
            slots: list[int] = []
            for expert in experts:
                indices.extend(positions[expert])
                slots.extend([self._lru[layer, expert]] * len(positions[expert]))
            return (
                torch.tensor(indices, dtype=torch.long, device=ids.device),
                torch.tensor(slots, dtype=torch.int32, device=ids.device),
            )

        # Hits are now the newest entries. If every requested expert fits,
        # loading the misses cannot evict them. Keep one product shape for
        # mixed and cold decode so BF16 rounding does not depend on cache state.
        if hits and misses and len(positions) <= self.capacity:
            protected = set(positions) if self._eviction == "lfu" else None
            for expert in misses:
                self._upload((layer, expert), gate_up, down, protected)
            yield routes(list(positions))
            return

        if hits:
            yield routes(hits)
        for group in batched(misses, self.capacity, strict=False):
            protected = set(group) if self._eviction == "lfu" else None
            for expert in group:
                self._upload((layer, expert), gate_up, down, protected)
            yield routes(group)
