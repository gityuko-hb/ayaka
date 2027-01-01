"""Device slots for experts that live packed in host RAM.

:class:`~ayaka.memory.expert_pool.PagedExpertPool` stages experts whose weights are one dtype, with
at most one scale per 128x128 block. Experts in NVFP4 or MXFP8 are several tensors of different
dtypes, and one model mixes both formats, so an expert's size depends on its layer. This cache
copies an expert as the bytes it is stored in and hands back views of them; what they mean is the
caller's business.

An entry is keyed by ``(layer id, expert id)``: by the weights, not by who uses them. A looped model
that runs a layer three times per token finds on the second pass what the first one loaded.

Evicting the least recently used expert is the worst choice here. Layers run in a fixed cycle, so
the oldest entries belong to the layer that runs next, and a cache smaller than the whole cycle
never hits. The order is known, so the victim is taken from the layer whose next run is farthest
away; within that layer, it is the least recently used expert. This assumes nothing about which
experts a layer will route to.

A layer that knows all the experts it needs asks for them at once (:meth:`PackedExpertCache.stage`).
They come in batches: the experts of a batch are on the device at the same time, and one launch can
compute all of them. There is one batch unless the layer needs more experts than there are slots.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import torch

from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence

    from torch import nn

    from ayaka.memory.weight_store import WeightStore

__all__ = [
    "PACKED_CACHE_PREFIX",
    "ExpertBatch",
    "PackedCacheStats",
    "PackedExpertCache",
    "packed_bytes",
    "piece_offsets",
    "split_slots",
]

#: Names of the buffers of a model that hold a cache's device memory start with this.
PACKED_CACHE_PREFIX: Final = "_packed_expert_cache_"

_ALIGN = 16


def _aligned(nbytes: int) -> int:
    return -(-nbytes // _ALIGN) * _ALIGN


def packed_bytes(pieces: Sequence[torch.Tensor]) -> int:
    """Bytes of the slot that holds ``pieces``, each aligned to 16 bytes."""
    return sum(_aligned(piece.numel() * piece.element_size()) for piece in pieces)


def piece_offsets(
    specs: Sequence[tuple[tuple[int, ...], torch.dtype]],
) -> tuple[tuple[int, ...], int]:
    """Where each piece of an expert starts in its slot, and the bytes of the slot."""
    offsets: list[int] = []
    start = 0
    for shape, dtype in specs:
        offsets.append(start)
        start += _aligned(_shape_numel(shape) * dtype.itemsize)
    return tuple(offsets), start


def split_slots(slots: int, layers_by_size: Mapping[int, int]) -> dict[int, int]:
    """Share ``slots`` between expert sizes by the number of layers that have each size.

    Every size gets at least one slot, which is enough to run: an expert only has to be on the
    device while its own rows are computed.
    """
    require_int(slots, "slots", minimum=1)
    total = sum(layers_by_size.values())
    return {
        size: max(1, slots * layers // total) for size, layers in sorted(layers_by_size.items())
    }


@dataclass(frozen=True, slots=True)
class PackedCacheStats:
    """What the cache did since it was made or cleared."""

    hits: int
    misses: int
    evictions: int
    uploaded_bytes: int

    @property
    def hit_rate(self) -> float:
        """Share of lookups served without a copy; ``0`` before the first one."""
        looked_up = self.hits + self.misses
        return self.hits / looked_up if looked_up else 0.0


@dataclass(frozen=True, slots=True)
class ExpertBatch:
    """Experts of one layer that are on the device at the same time.

    Attributes:
        addresses: ``{expert: device address of its bytes}``.
        uploads: ``(expert, memory)`` of the experts to copy before the batch is computed, and after
            the batch before it: that one may still read the same slots.
    """

    addresses: dict[int, int]
    uploads: tuple[tuple[int, torch.Tensor], ...]


class PackedExpertCache:
    """Experts on the device, one pool of equal slots per expert size.

    Args:
        slots: ``{bytes of a slot: slots of that size}``; see :func:`split_slots`.
        device: Where the slots live.
        layer_order: The layer ids of one forward pass in the order they run, repeats included.
    """

    def __init__(
        self, slots: Mapping[int, int], device: torch.device | str, *, layer_order: Sequence[int]
    ) -> None:
        if not slots:
            raise ValueError("the cache needs at least one slot size")
        if not layer_order:
            raise ValueError("the cache needs the order the layers run in")
        for size, count in slots.items():
            require_int(size, "slot size", minimum=1)
            require_int(count, "slots", minimum=1)
        self._storage = {
            _aligned(size): torch.empty(
                (count, _aligned(size)), dtype=torch.uint8, device=torch.device(device)
            )
            for size, count in slots.items()
        }
        # Per slot size and layer, expert id -> slot, least recently used first.
        self._resident: dict[int, dict[int, OrderedDict[int, int]]] = {
            size: {} for size in self._storage
        }
        self._free = {size: list(range(len(slab))) for size, slab in self._storage.items()}
        self._order = tuple(layer_order)
        self._cursor = len(self._order) - 1  # the run being served; the first one is next
        self._hits = self._misses = self._evictions = self._uploaded = 0
        self._unfilled: set[int] = set()
        self._store: WeightStore | None = None
        self._unit_names: dict[tuple[int, int], str] = {}
        self._owned: dict[tuple[int, int], tuple[int, int]] = {}
        self._owned_storage: dict[int, torch.Tensor] = {}

    @property
    def has_store(self) -> bool:
        """Whether this cache reads non-owned experts through a 3-tier :class:`WeightStore`."""
        return self._store is not None

    @property
    def nbytes(self) -> int:
        """Device bytes of every slot (staging plus permanently owned device experts)."""
        return sum(storage.numel() for storage in self._storage.values()) + sum(
            storage.numel() for storage in self._owned_storage.values()
        )

    def register_on(self, model: nn.Module) -> None:
        """Make the device memory of this cache buffers of ``model``, which count as weights."""
        for index, slab in enumerate((*self._storage.values(), *self._owned_storage.values())):
            model.register_buffer(f"{PACKED_CACHE_PREFIX}{index}", slab, persistent=False)

    def attach_store(
        self,
        store: WeightStore,
        unit_names: Mapping[tuple[int, int], str],
        owned_keys: Iterable[tuple[tuple[int, int], int]] = (),
    ) -> dict[tuple[int, int], torch.Tensor]:
        """Bind a 3-tier :class:`WeightStore` (DEVICE owned + HOST RAM + FILE NVMe).

        Args:
            store: Store holding HOST and FILE experts and claiming DEVICE-owned slots.
            unit_names: Map from ``(layer_id, expert_id)`` to :class:`WeightUnit` name.
            owned_keys: ``((layer_id, expert_id), slab_bytes)`` pairs permanently owned on device.

        Returns:
            Map from each owned ``(layer_id, expert_id)`` to its permanent device byte vector so
            the loader can claim it directly into ``store``.
        """
        device = next(iter(self._storage.values())).device
        self._store = store
        self._unit_names = dict(unit_names)
        by_size: dict[int, list[tuple[int, int]]] = {}
        for key, raw_size in owned_keys:
            by_size.setdefault(_aligned(raw_size), []).append(key)
        claimed: dict[tuple[int, int], torch.Tensor] = {}
        for size, keys in sorted(by_size.items()):
            slab = torch.empty((len(keys), size), dtype=torch.uint8, device=device)
            self._owned_storage[size] = slab
            for idx, key in enumerate(keys):
                self._owned[key] = (size, idx)
                claimed[key] = slab[idx]
        return claimed

    def fetch_placed(
        self,
        key: tuple[int, int],
        piece_specs: Sequence[tuple[tuple[int, ...], torch.dtype]],
    ) -> tuple[torch.Tensor, ...]:
        """Fetch an expert from permanent device storage or 3-tier :class:`WeightStore`."""
        store = self._store
        if store is None:
            raise RuntimeError("fetch_placed requires attach_store() first")
        layer, expert = key
        self._seek(layer)
        owned_loc = self._owned.get(key)
        if owned_loc is not None:
            size, idx = owned_loc
            self._hits += 1
            return self._views_from_specs(self._owned_storage[size][idx], piece_specs)
        size = sum(_aligned(_shape_numel(shape) * dtype.itemsize) for shape, dtype in piece_specs)
        storage = self._storage.get(size)
        if storage is None:
            raise ValueError(f"no slots of {size} bytes; the cache has {sorted(self._storage)}")
        resident = self._resident[size].setdefault(layer, OrderedDict())
        slot = resident.get(expert)
        if slot is not None:
            resident.move_to_end(expert)
            self._hits += 1
            return self._views_from_specs(storage[slot], piece_specs)
        self._misses += 1
        slot = self._free[size].pop() if self._free[size] else self._evict(size)
        store.read_into(self._unit_names[key], storage[slot])
        self._uploaded += size
        resident[expert] = slot
        return self._views_from_specs(storage[slot], piece_specs)

    def stage(self, layer: int, experts: Sequence[int], nbytes: int) -> tuple[ExpertBatch, ...]:
        """Give every one of ``experts`` a slot of ``nbytes`` bytes, in as few batches as fit.

        The caller fills each batch with :meth:`fill` and computes it before it fills the next one.
        The first batch has everything that is on the device already.
        """
        self._seek(layer)
        size = _aligned(nbytes)
        storage = self._storage.get(size)
        if storage is None:
            raise ValueError(f"no slots of {size} bytes; the cache has {sorted(self._storage)}")
        resident = self._resident[size].setdefault(layer, OrderedDict())
        base = storage.data_ptr()
        addresses: dict[int, int] = {}
        missing: list[int] = []
        in_use: set[int] = set()
        for expert in experts:
            owned = self._owned.get((layer, expert))
            if owned is not None:
                addresses[expert] = self._owned_storage[owned[0]].data_ptr() + owned[0] * owned[1]
            elif expert in resident:
                addresses[expert] = base + resident[expert] * size
                resident.move_to_end(expert)
                in_use.add(expert)
            else:
                missing.append(expert)
        self._hits += len(addresses)
        self._misses += len(missing)
        batches: list[ExpertBatch] = []
        uploads: list[tuple[int, torch.Tensor]] = []
        for expert in missing:
            slot = self._free[size].pop() if self._free[size] else None
            if slot is None and len(in_use) == len(storage):
                # Every slot serves this batch. The next one may take all of them.
                batches.append(ExpertBatch(addresses, tuple(uploads)))
                addresses, uploads = {}, []
                in_use.clear()
            if slot is None:
                slot = self._evict(size, keep=(layer, in_use))
            resident[expert] = slot
            in_use.add(expert)
            addresses[expert] = base + slot * size
            uploads.append((expert, storage[slot]))
        batches.append(ExpertBatch(addresses, tuple(uploads)))
        for batch in batches:
            if batch.uploads:
                self._unfilled.add(id(batch))
        return tuple(batches)

    @contextmanager
    def staged(
        self, layer: int, experts: Sequence[int], nbytes: int
    ) -> Generator[tuple[ExpertBatch, ...]]:
        """Stage ``experts`` in a transaction that rolls back resident state on failure.

        Any exception between staging and the last :meth:`fill` — including OOM, launch errors, or
        leaving a batch with pending uploads unfilled — forgets all staged resident mappings while
        preserving permanently owned slots.
        """
        batches = self.stage(layer, experts, nbytes)
        try:
            yield batches
        except BaseException:
            self._forget()
            raise
        else:
            if any(id(batch) in self._unfilled for batch in batches):
                self._forget()

    def fill(
        self,
        layer: int,
        batch: ExpertBatch,
        pieces: Callable[[int], Sequence[torch.Tensor]] | None = None,
    ) -> None:
        """Copy the experts of ``batch`` that are not on the device yet.

        They come from the :class:`WeightStore`, or without one from ``pieces``, which gives the
        host tensors of an expert.
        """
        try:
            for expert, memory in batch.uploads:
                if self._store is not None:
                    self._store.read_into(self._unit_names[layer, expert], memory)
                elif pieces is not None:
                    held = pieces(expert)
                    for view, piece in zip(self._views(memory, held), held, strict=True):
                        view.copy_(piece, non_blocking=piece.is_pinned())
                else:
                    raise RuntimeError("a cache without a store needs the pieces of an expert")
                self._uploaded += len(memory)
        except BaseException:
            # The slots of this batch and of later ones are booked but hold something else.
            self._forget()
            raise
        self._unfilled.discard(id(batch))

    @property
    def stats(self) -> PackedCacheStats:
        """Counters since construction or :meth:`clear`."""
        return PackedCacheStats(self._hits, self._misses, self._evictions, self._uploaded)

    def clear(self) -> None:
        """Forget every resident expert and reset the counters; the slots stay allocated."""
        self._forget()
        self._cursor = len(self._order) - 1
        self._hits = self._misses = self._evictions = self._uploaded = 0
        self._unfilled: set[int] = set()

    def _forget(self) -> None:
        self._unfilled.clear()
        for size, resident in self._resident.items():
            resident.clear()
            self._free[size] = list(range(len(self._storage[size])))

    def fetch(
        self, key: tuple[int, int], pieces: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, ...]:
        """The device copy of the host tensors ``pieces`` of expert ``key``.

        The views are valid until a later :meth:`fetch` of the same size evicts the slot. Kernels
        already queued on the current stream still read the old bytes: the copy that replaces them
        is queued after them.
        """
        size = packed_bytes(pieces)
        storage = self._storage.get(size)
        if storage is None:
            raise ValueError(f"no slots of {size} bytes; the cache has {sorted(self._storage)}")
        layer, expert = key
        self._seek(layer)
        resident = self._resident[size].setdefault(layer, OrderedDict())
        slot = resident.get(expert)
        if slot is not None:
            resident.move_to_end(expert)
            self._hits += 1
            return self._views(storage[slot], pieces)
        self._misses += 1
        slot = self._free[size].pop() if self._free[size] else self._evict(size)
        views = self._views(storage[slot], pieces)
        for view, piece in zip(views, pieces, strict=True):
            view.copy_(piece, non_blocking=piece.is_pinned())
        self._uploaded += size
        resident[expert] = slot
        return views

    def _distance(self, layer: int) -> int:
        """Runs from the current one to the next run of ``layer``, at least 1."""
        count = len(self._order)
        for ahead in range(1, count + 1):
            if self._order[(self._cursor + ahead) % count] == layer:
                return ahead
        raise ValueError(f"layer {layer} is not one of the layers the cache was made for")

    def _evict(self, size: int, keep: tuple[int, Collection[int]] = (-1, ())) -> int:
        """Take the slot of the expert whose layer runs again last.

        ``keep`` names a layer and the experts of it that must stay.
        """
        kept_layer, kept = keep
        held = {
            layer: experts
            for layer, experts in self._resident[size].items()
            if len(experts) > (len(kept) if layer == kept_layer else 0)
        }
        victim = max(held, key=self._distance)
        experts = held[victim]
        kept = kept if victim == kept_layer else ()
        self._evictions += 1
        return experts.pop(next(expert for expert in experts if expert not in kept))

    def _seek(self, layer: int) -> None:
        """Move on to the next run of ``layer``, unless it is the one being served."""
        if layer != self._order[self._cursor]:
            self._cursor = (self._cursor + self._distance(layer)) % len(self._order)

    @staticmethod
    def _views(slab: torch.Tensor, pieces: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        views: list[torch.Tensor] = []
        start = 0
        for piece in pieces:
            nbytes = piece.numel() * piece.element_size()
            views.append(slab[start : start + nbytes].view(piece.dtype).view(piece.shape))
            start += _aligned(nbytes)
        return tuple(views)

    @staticmethod
    def _views_from_specs(
        slab: torch.Tensor, specs: Sequence[tuple[tuple[int, ...], torch.dtype]]
    ) -> tuple[torch.Tensor, ...]:
        views: list[torch.Tensor] = []
        start = 0
        for shape, dtype in specs:
            nbytes = _shape_numel(shape) * dtype.itemsize
            views.append(slab[start : start + nbytes].view(dtype).view(shape))
            start += _aligned(nbytes)
        return tuple(views)


def _shape_numel(shape: tuple[int, ...]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total
