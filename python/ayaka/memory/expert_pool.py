"""One bounded LRU of immutable host experts shared by equal-shaped MoE layers."""

from __future__ import annotations

import contextlib
import heapq
from collections import OrderedDict
from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, cast

import torch
from torch.nn import functional

from ayaka.memory.cpu_simd import (
    cpu_bf16_gemv,
    cpu_fp8_block128_gemv,
    has_native_cpu_simd,
)
from ayaka.memory.pure_cache import PureCache, PureCacheKind, PureCacheStepResult
from ayaka.memory.staging import StagingRing
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

__all__ = ["ExpertPool", "ExpertSource", "PagedExpertPool", "PagedExpertStats"]

#: Routes up to which the experts' weights are gathered into one batched product.
_GATHER_MAX_ROUTES: Final = 32
#: Mean routes per expert up to which an eager group runs in the indexed kernel.
_INDEXED_MAX_ROUTES_PER_EXPERT: Final = 2.0
#: Most rows of one expert that a program of the grouped FP8 kernels takes.
_TILE_ROWS: Final = 32
#: Bounded host pinned staging ring ceiling (96 MiB) for pageable/mmap expert transfers.
_STAGING_RING_MAX_BYTES: Final = 96 * 2**20


#: Alignment inside a single contiguous GPU/host expert slot slab (satisfies uint4 & TMA alignment).
_SLOT_ALIGN_BYTES: Final = 16


def _align16(nbytes: int) -> int:
    return (nbytes + _SLOT_ALIGN_BYTES - 1) & ~(_SLOT_ALIGN_BYTES - 1)


def _compute_slab_layout(
    hidden_size: int,
    intermediate_size: int,
    slot_dtype: torch.dtype,
    fp8: bool,
) -> tuple[int, int, int, int, int]:
    """Return ``(slab_bytes, off_gu, off_dn, off_gus, off_dns)`` for one expert slot."""
    w_elem = torch.empty(0, dtype=slot_dtype).element_size()
    gu_bytes = 2 * intermediate_size * hidden_size * w_elem
    dn_bytes = hidden_size * intermediate_size * w_elem
    off_gu = 0
    off_dn = _align16(gu_bytes)
    if not fp8:
        return (_align16(off_dn + dn_bytes), off_gu, off_dn, 0, 0)
    gus_bytes = ((2 * intermediate_size) // 128) * (hidden_size // 128) * 4
    dns_bytes = (hidden_size // 128) * (intermediate_size // 128) * 4
    off_gus = _align16(off_dn + dn_bytes)
    off_dns = _align16(off_gus + gus_bytes)
    slab_bytes = _align16(off_dns + dns_bytes)
    return (slab_bytes, off_gu, off_dn, off_gus, off_dns)


def _build_slab_views(
    slab: torch.Tensor,
    rows: int,
    layout: tuple[int, int, int, int, int],
    hidden_size: int,
    intermediate_size: int,
    slot_dtype: torch.dtype,
    fp8: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Build 3D weight (and FP32 scale) strided views over a ``[rows, slab_bytes]`` uint8 slab."""
    slab_bytes, off_gu, off_dn, off_gus, off_dns = layout
    w_elem = torch.empty(0, dtype=slot_dtype).element_size()
    flat_w = slab.reshape(-1).view(slot_dtype)
    w_stride0 = slab_bytes // w_elem
    gu = flat_w.as_strided(
        (rows, 2 * intermediate_size, hidden_size),
        (w_stride0, hidden_size, 1),
        off_gu // w_elem,
    )
    dn = flat_w.as_strided(
        (rows, hidden_size, intermediate_size),
        (w_stride0, intermediate_size, 1),
        off_dn // w_elem,
    )
    if not fp8:
        return (gu, dn, None, None)
    flat_s = slab.reshape(-1).view(torch.float32)
    s_stride0 = slab_bytes // 4
    gus = flat_s.as_strided(
        (rows, (2 * intermediate_size) // 128, hidden_size // 128),
        (s_stride0, hidden_size // 128, 1),
        off_gus // 4,
    )
    dns = flat_s.as_strided(
        (rows, hidden_size // 128, intermediate_size // 128),
        (s_stride0, intermediate_size // 128, 1),
        off_dns // 4,
    )
    return (gu, dn, gus, dns)


def _validate_host_slab(host_slab: torch.Tensor, num_experts: int, slab_bytes: int) -> None:
    expected = (num_experts, slab_bytes)
    if (
        host_slab.device.type != "cpu"
        or host_slab.dtype != torch.uint8
        or not host_slab.is_contiguous()
        or tuple(host_slab.shape) != expected
    ):
        raise ValueError(f"expected contiguous CPU uint8 host_slab of shape {expected}")


class _PinnedHostBuffer:
    """Owns an exact-size ``cudaHostAlloc`` allocation for ``numpy`` / ``torch.from_numpy``."""

    __slots__ = ("__array_interface__", "_ptr", "nbytes")

    def __init__(self, ptr: int, nbytes: int) -> None:
        self._ptr = ptr
        self.nbytes = nbytes
        self.__array_interface__: dict[str, Any] = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", 0)
        if ptr:
            self._ptr = 0
            with contextlib.suppress(Exception):
                from ayaka.memory import _native_paged_pool as native_pool

                native_pool.free_pinned_host(ptr)


def _alloc_exact_pinned_slab(rows: int, slab_bytes: int) -> torch.Tensor:
    total_bytes = rows * slab_bytes
    from ayaka.memory import _native_paged_pool as native_pool

    if total_bytes > 0 and native_pool.is_available():
        ptr = native_pool.alloc_pinned_host(total_bytes)
        if ptr:
            import numpy as np

            buf = _PinnedHostBuffer(ptr, total_bytes)
            arr = np.asarray(buf, dtype=np.uint8)
            tensor: torch.Tensor = cast("Any", torch).from_numpy(arr)
            return tensor.view(rows, slab_bytes)
    from ayaka.utils.torch_memory import empty_host_tensor

    slab, _ = empty_host_tensor((rows, slab_bytes), torch.uint8, pinned=True, allow_pageable=True)
    return slab


class ExpertSource(Protocol):
    """Where the experts live that a pool has no slot of their own for."""

    def read_expert(self, layer_idx: int, expert_id: int, memory: torch.Tensor) -> None:
        """Copy one expert to ``memory``, a ``uint8`` vector laid out like a slot of the pool."""
        ...


class _IndexedRows(Protocol):
    def __call__(
        self,
        rows: torch.Tensor,
        token_ids: torch.Tensor,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        slots: torch.Tensor,
        /,
        *,
        gate_up_scale: torch.Tensor | None,
        down_scale: torch.Tensor | None,
    ) -> torch.Tensor | None: ...


class _GroupedRows(Protocol):
    def __call__(
        self,
        rows: torch.Tensor,
        tokens: torch.Tensor,
        tiles: torch.Tensor,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_scale: torch.Tensor,
        /,
    ) -> torch.Tensor | None: ...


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


@dataclass(frozen=True, slots=True)
class PagedExpertStats:
    """Live telemetry for :class:`PagedExpertPool`."""

    capacity: int
    occupied_slots: int
    pinned_slots: int
    hits: int
    misses: int
    prefetches: int
    evictions: int
    host_compute_calls: int
    uploaded_bytes: int
    staged_copies: int = 0
    owned_slots: int = 0
    owned_hits: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0


class PagedExpertPool:
    """In-Graph Paged Expert pool with fixed-address VRAM slot table, async DMA prefetch,
    LFU-EMA eviction, and Roofline host-CPU cold-expert execution.

    Slot ``0`` is always a zero-filled padding/sentinel slot so in-graph CUDA Graph replays
    never read out of bounds even if an expert is absent from VRAM. Physical slots ``1..slots``
    live at fixed device addresses for the lifetime of the pool, and ``slot_table[layer, expert]``
    is updated in place between graph replays.

    With :meth:`attach_source` the pool stops being a cache of a full copy in host RAM. Some slots
    then own their experts for good, and the others hold copies of experts read from the source.
    """

    def __init__(
        self,
        slots: int,
        num_layers: int,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        *,
        dtype: torch.dtype,
        device: torch.device | str,
        ema_decay: float = 0.92,
        host_compute_max_rows: int = 0,
        use_pure_cache: bool = True,
        pure_cache_routing: bool = False,
        fp8: bool = False,
        contiguous: bool = False,
    ) -> None:
        self.capacity = require_int(slots, "slots", minimum=1)
        self.num_layers = require_int(num_layers, "num_layers", minimum=1)
        self.num_experts = require_int(num_experts, "num_experts", minimum=1)
        self.hidden_size = require_int(hidden_size, "hidden_size", minimum=1)
        self.intermediate_size = require_int(intermediate_size, "intermediate_size", minimum=1)
        self._pure_cache_routing = bool(pure_cache_routing)
        self.host_compute_max_rows = require_int(
            host_compute_max_rows, "host_compute_max_rows", minimum=0
        )
        if not 0.0 < ema_decay <= 1.0:
            raise ValueError(f"ema_decay must be in (0, 1], got {ema_decay}")
        self._ema_decay = float(ema_decay)
        self.fp8 = bool(fp8)
        self.compute_dtype = dtype

        dev = torch.device(device)
        self._device = dev
        slot_dtype = torch.float8_e4m3fn if self.fp8 else dtype
        if self.fp8 and (self.hidden_size % 128 or self.intermediate_size % 128):
            raise ValueError("FP8 PagedExpertPool requires 128-aligned hidden/intermediate")
        self._layout = _compute_slab_layout(
            self.hidden_size, self.intermediate_size, slot_dtype, self.fp8
        )
        self._slab_bytes = self._layout[0]
        # Slot 0 is the zero-filled padding/miss sentinel; usable slots are 1..capacity.
        if dev.type == "cuda" or contiguous:
            self._slab: torch.Tensor | None = torch.zeros(
                (self.capacity + 1, self._slab_bytes), dtype=torch.uint8, device=dev
            )
            self.gate_up, self.down, self.gate_up_scale, self.down_scale = _build_slab_views(
                self._slab,
                self.capacity + 1,
                self._layout,
                self.hidden_size,
                self.intermediate_size,
                slot_dtype,
                self.fp8,
            )
            self.bytes_per_slot = self._slab_bytes
        else:
            self._slab = None
            self.gate_up = torch.zeros(
                self.capacity + 1,
                2 * self.intermediate_size,
                self.hidden_size,
                dtype=slot_dtype,
                device=dev,
            )
            self.down = torch.zeros(
                self.capacity + 1,
                self.hidden_size,
                self.intermediate_size,
                dtype=slot_dtype,
                device=dev,
            )
            if self.fp8:
                self.gate_up_scale = torch.zeros(
                    self.capacity + 1,
                    (2 * self.intermediate_size) // 128,
                    self.hidden_size // 128,
                    dtype=torch.float32,
                    device=dev,
                )
                self.down_scale = torch.zeros(
                    self.capacity + 1,
                    self.hidden_size // 128,
                    self.intermediate_size // 128,
                    dtype=torch.float32,
                    device=dev,
                )
            else:
                self.gate_up_scale = None
                self.down_scale = None
            scale_nbytes = (
                (self.gate_up_scale.nbytes + self.down_scale.nbytes)
                if self.gate_up_scale is not None and self.down_scale is not None
                else 0
            )
            self.bytes_per_slot = (self.gate_up.nbytes + self.down.nbytes + scale_nbytes) // (
                self.capacity + 1
            )
        self.slot_table = torch.zeros(
            (self.num_layers, self.num_experts), dtype=torch.int32, device=dev
        )

        # Host-side bookkeeping synchronized with device slot_table.
        self._key_to_slot: dict[tuple[int, int], int] = {}
        self._slot_to_key: dict[int, tuple[int, int]] = {}
        self._free_slots: list[int] = list(range(self.capacity, 0, -1))
        self._pinned: set[tuple[int, int]] = set()
        self._ema_scores: dict[tuple[int, int], float] = {}
        self._step_clock = 0
        self._last_touch: dict[tuple[int, int], int] = {}
        self._evict_heap: list[tuple[float, int, tuple[int, int]]] = []
        self._slot_table_dirty = False

        # Experts that live in a slot and nowhere else, and where all the others are read from.
        self._owned: dict[tuple[int, int], int] = {}
        self._source: ExpertSource | None = None
        self._ring: StagingRing | None = None
        self.owned_hits = 0
        #: Steps that asked for an expert, prompt chunks aside: they ask for nearly all of them.
        self._uses: dict[tuple[int, int], int] = {}

        # Native C++ slot/eviction controller used on CUDA SplitGraph fast paths.
        self._cpp_pool: int | None = None
        self._cpp_active = False
        self._sync_k2s: torch.Tensor | None = None
        self._sync_scores: torch.Tensor | None = None
        self._sync_touch: torch.Tensor | None = None
        self._sync_pinned: torch.Tensor | None = None
        if dev.type == "cuda":
            from ayaka.memory import _native_paged_pool as native_pool

            if native_pool.is_available():
                self._cpp_pool = native_pool.paged_pool_create(
                    self.capacity, self.num_layers, self.num_experts, self._ema_decay
                )

        # Dedicated async DMA stream + reusable completion events on CUDA.
        self._dma_stream: Any = torch.cuda.Stream(device=dev) if dev.type == "cuda" else None
        self._dma_events: tuple[Any, Any] = (
            (torch.cuda.Event(), torch.cuda.Event()) if dev.type == "cuda" else (None, None)
        )
        self._compute_event: Any = torch.cuda.Event() if dev.type == "cuda" else None
        self._layer_events: dict[int, Any] = {}
        self._slot_dma_events: dict[int, Any] = {}
        #: Set while decode graphs are captured: runs host work between two graphs of a step.
        self.graph_split: Callable[[Callable[[], None]], None] | None = None
        #: Rows of the decode step being replayed; the rows after them are padding.
        self.graph_rows = 0
        self._routed_event: Any = torch.cuda.Event() if dev.type == "cuda" else None
        self._tok_ids_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._pure_cache: PureCache | None = (
            PureCache(self.capacity, device=dev)
            if (use_pure_cache and self.capacity >= 2)
            else None
        )

        self._hits = 0
        self._misses = 0
        self.prefetches = 0
        self._evictions = 0
        self.host_compute_calls = 0
        self.staged_copies = 0

        # Lazy bounded pinned double-buffer ring for pageable/mmap host expert DMA.
        self._staging_depth = 0
        self._staging_cursor = 0
        self._staging_gu: torch.Tensor | None = None
        self._staging_dn: torch.Tensor | None = None
        self._staging_gu_scale: torch.Tensor | None = None
        self._staging_dn_scale: torch.Tensor | None = None
        self._staging_events: list[Any] = []
        self._staging_recorded: list[bool] = []

    def __del__(self) -> None:
        handle = getattr(self, "_cpp_pool", None)
        if handle:
            self._cpp_pool = None
            with contextlib.suppress(Exception):
                from ayaka.memory import _native_paged_pool as native_pool

                native_pool.paged_pool_destroy(handle)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def slab_bytes(self) -> int:
        """Byte stride of one expert slot inside the contiguous slab."""
        return self._slab_bytes

    def _cpp_counters(self) -> tuple[int, int, int, int, int]:
        handle = self._cpp_pool
        if handle is None:
            raise RuntimeError("C++ pool handle is unavailable")
        from ayaka.memory import _native_paged_pool as native_pool

        return native_pool.paged_pool_get_counters(handle)

    @property
    def hits(self) -> int:
        if self._cpp_active and self._cpp_pool is not None:
            return self._cpp_counters()[2]
        return self._hits

    @hits.setter
    def hits(self, value: int) -> None:
        self._ensure_python_state()
        self._hits = value

    @property
    def misses(self) -> int:
        if self._cpp_active and self._cpp_pool is not None:
            return self._cpp_counters()[3]
        return self._misses

    @misses.setter
    def misses(self, value: int) -> None:
        self._ensure_python_state()
        self._misses = value

    @property
    def evictions(self) -> int:
        if self._cpp_active and self._cpp_pool is not None:
            return self._cpp_counters()[4]
        return self._evictions

    @evictions.setter
    def evictions(self, value: int) -> None:
        self._ensure_python_state()
        self._evictions = value

    @property
    def uploaded_bytes(self) -> int:
        return (self.misses + self.prefetches) * self.bytes_per_slot

    def stats(self) -> PagedExpertStats:
        if self._cpp_active and self._cpp_pool is not None:
            occ, pin, hits, misses, evictions = self._cpp_counters()
            return PagedExpertStats(
                capacity=self.capacity,
                occupied_slots=occ,
                pinned_slots=pin,
                hits=hits,
                misses=misses,
                prefetches=self.prefetches,
                evictions=evictions,
                host_compute_calls=self.host_compute_calls,
                uploaded_bytes=(misses + self.prefetches) * self.bytes_per_slot,
            )
        return PagedExpertStats(
            capacity=self.capacity,
            occupied_slots=len(self._key_to_slot),
            pinned_slots=len(self._pinned),
            hits=self._hits,
            misses=self._misses,
            prefetches=self.prefetches,
            evictions=self._evictions,
            host_compute_calls=self.host_compute_calls,
            uploaded_bytes=(self._misses + self.prefetches) * self.bytes_per_slot,
            staged_copies=self.staged_copies,
            owned_slots=len(self._owned),
            owned_hits=self.owned_hits,
        )

    def attach_source(
        self, source: ExpertSource, owned: Sequence[tuple[int, int]]
    ) -> dict[tuple[int, int], torch.Tensor]:
        """Give a slot to each ``(layer, expert)`` of ``owned``; read the rest from ``source``.

        An owned expert is never evicted, since its slot is the only place that has it. The other
        ``capacity - len(owned)`` slots hold copies. Call it once, before the first dispatch, on a
        pool with a contiguous slab.

        Returns:
            The bytes of each owned expert's slot, for the caller to fill.
        """
        if self._slab is None:
            raise ValueError("a source needs a contiguous pool of experts")
        if self._source is not None or self._key_to_slot:
            raise RuntimeError("the pool already holds experts")
        if len(set(owned)) != len(owned) or len(owned) >= self.capacity:
            raise ValueError("owned experts must be distinct and leave a slot for copies")
        self._source = source
        self._owned = {key: slot for slot, key in enumerate(owned, start=1)}
        self._restore_owned()
        if self._device.type == "cuda":
            self._ring = StagingRing(self.capacity - len(owned), self._slab_bytes)
        slab = self._slab
        return {key: slab[slot] for key, slot in self._owned.items()}

    def uses(self) -> dict[tuple[int, int], int]:
        """How many decode steps asked for each ``(layer, expert)``; only with a source."""
        return dict(self._uses)

    def _restore_owned(self) -> None:
        """Put the owned experts back in the tables, with the other slots free."""
        self._key_to_slot.update(self._owned)
        self._slot_to_key.update((slot, key) for key, slot in self._owned.items())
        self._free_slots = list(range(self.capacity, len(self._owned), -1))

    @property
    def copy_slots(self) -> int:
        """Slots that hold copies: all of them, unless some own their expert."""
        return self.capacity - len(self._owned)

    @property
    def has_source(self) -> bool:
        """Whether experts are read from a source instead of host tensors given to each call."""
        return self._source is not None

    def _fits(self, keys: set[tuple[int, int]]) -> bool:
        """Whether ``keys`` can be resident together, next to the pinned and owned experts."""
        if self._owned:
            keys = {key for key in keys if key not in self._owned}
        return len(keys | self._pinned) <= self.capacity - len(self._owned)

    @property
    def pure_cache(self) -> PureCache | None:
        """Underlying GPU/CPU S3-FIFO :class:`PureCache` for in-graph expert eviction."""
        return self._pure_cache

    def route_with_pure_cache(
        self,
        layer_idx: int,
        expert_ids: torch.Tensor,
        *,
        pin_on_hit: bool = False,
        pin_on_admit: bool = False,
    ) -> PureCacheStepResult:
        """Run 100% GPU-resident S3-FIFO lookup/admit/evict for routed ``expert_ids``.

        Returns 1-based physical slot indices (``0`` if all slots are pinned) matching
        ``self.gate_up[slot]`` / ``self.down[slot]`` with zero host synchronization.
        """
        if self._pure_cache is None:
            raise RuntimeError("PureCache is disabled or requires capacity >= 2")
        self._validate_layer(layer_idx)
        flat = expert_ids.reshape(-1).to(device=self._device, dtype=torch.int64)
        # Pack (PureCacheKind.MOE_EXPERT << 62) | (layer_idx << 20) | expert_id in signed int64
        # (bit 63 = 1 -> negative int64 with identical bit pattern to uint64).
        kind_bits = -(1 << 63) if (int(PureCacheKind.MOE_EXPERT) & 2) else 0
        kind_bits |= (int(PureCacheKind.MOE_EXPERT) & 1) << 62
        keys = (flat & 0xFFFFF) | ((int(layer_idx) & 0xFFFFF) << 20) | kind_bits
        res = self._pure_cache.step(keys, pin_on_hit=pin_on_hit, pin_on_admit=pin_on_admit)
        # Map 0-based PureCache slots to 1-based PagedExpertPool slots (0 = sentinel)
        slots_1based = torch.where(res.slots >= 0, res.slots + 1, torch.zeros_like(res.slots))
        return PureCacheStepResult(
            slots=slots_1based,
            is_hit=res.is_hit,
            evicted_keys=res.evicted_keys,
            evicted_slots=res.evicted_slots + 1,
            num_evicted=res.num_evicted,
        )

    def pack_host_slab(
        self,
        gate_up_host: torch.Tensor,
        down_host: torch.Tensor,
        scales: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        """Pack one layer's host experts (+ optional FP8 scales) into one pinned ``uint8`` slab."""
        self._validate_host(gate_up_host, down_host, scales)
        slab = _alloc_exact_pinned_slab(self.num_experts, self._slab_bytes)
        gu_view, dn_view, gus_view, dns_view = _build_slab_views(
            slab,
            self.num_experts,
            self._layout,
            self.hidden_size,
            self.intermediate_size,
            self.gate_up.dtype,
            self.fp8,
        )
        gu_view.copy_(gate_up_host)
        dn_view.copy_(down_host)
        if gus_view is not None and dns_view is not None and scales is not None:
            gus_view.copy_(scales[0])
            dns_view.copy_(scales[1])
            return slab, (gu_view, dn_view), (gus_view, dns_view)
        return slab, (gu_view, dn_view), None

    def _ensure_sync_buffers(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            self._sync_k2s is None
            or self._sync_scores is None
            or self._sync_touch is None
            or self._sync_pinned is None
        ):
            total = self.num_layers * self.num_experts
            self._sync_k2s = torch.zeros(total, dtype=torch.int32)
            self._sync_scores = torch.zeros(total, dtype=torch.float64)
            self._sync_touch = torch.zeros(total, dtype=torch.int64)
            self._sync_pinned = torch.zeros(total, dtype=torch.uint8)
        return self._sync_k2s, self._sync_scores, self._sync_touch, self._sync_pinned

    def _ensure_cpp_state(self) -> None:
        if self._cpp_active or self._cpp_pool is None:
            return
        if self._device.type == "cuda" and (self._layer_events or self._slot_dma_events):
            cur_stream = torch.cuda.current_stream(self._device)
            for ev in self._layer_events.values():
                cur_stream.wait_event(ev)
            for ev in self._slot_dma_events.values():
                cur_stream.wait_event(ev)
            self._layer_events.clear()
            self._slot_dma_events.clear()
        k2s, scores, touch, pinned_buf = self._ensure_sync_buffers()
        k2s.zero_()
        scores.zero_()
        touch.zero_()
        pinned_buf.zero_()
        num_exp = self.num_experts
        for (l_idx, e_idx), s_idx in self._key_to_slot.items():
            k2s[l_idx * num_exp + e_idx] = s_idx
        for (l_idx, e_idx), sc in self._ema_scores.items():
            scores[l_idx * num_exp + e_idx] = sc
        for (l_idx, e_idx), tc in self._last_touch.items():
            touch[l_idx * num_exp + e_idx] = tc
        for l_idx, e_idx in self._pinned:
            pinned_buf[l_idx * num_exp + e_idx] = 1
        from ayaka.memory import _native_paged_pool as native_pool

        native_pool.paged_pool_push_state(
            self._cpp_pool,
            k2s,
            scores,
            touch,
            pinned_buf,
            step_clock=self._step_clock,
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
        )
        self._cpp_active = True

    def _ensure_python_state(self) -> None:
        if not self._cpp_active or self._cpp_pool is None:
            return
        k2s_t, scores_t, touch_t, _ = self._ensure_sync_buffers()
        from ayaka.memory import _native_paged_pool as native_pool

        clock, hits, misses, evictions = native_pool.paged_pool_pull_state(
            self._cpp_pool, k2s_t, scores_t, touch_t
        )
        k2s = cast("list[int]", k2s_t.numpy().tolist())
        scores = cast("list[float]", scores_t.numpy().tolist())
        touches = cast("list[int]", touch_t.numpy().tolist())
        num_exp = self.num_experts
        self._key_to_slot.clear()
        self._slot_to_key.clear()
        self._ema_scores.clear()
        self._last_touch.clear()
        for flat_k, slot in enumerate(k2s):
            t_val = touches[flat_k]
            if t_val != 0 or slot > 0:
                key = (flat_k // num_exp, flat_k % num_exp)
                if t_val != 0:  # negative after a scan, see _touch
                    self._ema_scores[key] = scores[flat_k]
                    self._last_touch[key] = t_val
                if slot > 0:
                    self._key_to_slot[key] = slot
                    self._slot_to_key[slot] = key
        self._free_slots = [s for s in range(self.capacity, 0, -1) if s not in self._slot_to_key]
        self._compact_heap()
        self._step_clock = clock
        self._hits = hits
        self._misses = misses
        self._evictions = evictions
        self._slot_table_dirty = True
        self._cpp_active = False

    def clear(self) -> None:
        """Invalidate all slots (keeping fixed tensor addresses intact for CUDA Graphs)."""
        self._cpp_active = False
        if self._cpp_pool is not None:
            from ayaka.memory import _native_paged_pool as native_pool

            native_pool.paged_pool_clear(self._cpp_pool)
        self._key_to_slot.clear()
        self._slot_to_key.clear()
        self._free_slots = list(range(self.capacity, 0, -1))
        self._pinned.clear()
        self._ema_scores.clear()
        self._last_touch.clear()
        self._evict_heap.clear()
        self._slot_table_dirty = False
        if self._device.type == "cuda" and (self._layer_events or self._slot_dma_events):
            cur_stream = torch.cuda.current_stream(self._device)
            for ev in self._layer_events.values():
                cur_stream.wait_event(ev)
            for ev in self._slot_dma_events.values():
                cur_stream.wait_event(ev)
        self._layer_events.clear()
        self._slot_dma_events.clear()
        self.slot_table.zero_()
        if self._slab is not None:
            self._slab[0].zero_()
        else:
            self.gate_up[0].zero_()
            self.down[0].zero_()
        if self._pure_cache is not None:
            self._pure_cache.reset()
        self._step_clock = 0
        self._hits = self._misses = self.prefetches = self._evictions = self.host_compute_calls = 0
        self.staged_copies = self.owned_hits = 0
        if self._owned:
            self._restore_owned()

    def _validate_layer(self, layer_idx: int) -> None:
        if not 0 <= layer_idx < self.num_layers:
            raise ValueError(f"layer_idx {layer_idx} out of range [0, {self.num_layers})")

    def _touch(self, key: tuple[int, int], *, scan: bool = False) -> None:
        """Record a use of ``key``; in a ``scan`` it is the next to go, not the last.

        A prompt chunk uses most experts of layer 0, then of layer 1, and the next chunk starts
        again at layer 0. With fewer slots than experts, evicting the least recently used one drops
        each expert just before its next use. A scan therefore leaves the frequency score alone, so
        the experts decode uses keep their slots, and stores a negative stamp, so that among equal
        scores the most recent use is evicted first.
        """
        if key in self._owned:
            return  # never a victim, so nothing to rank
        self._step_clock += 1
        score = self._ema_scores.get(key, 0.0)
        if not scan:
            score = score * self._ema_decay + 1.0
        stamp = -self._step_clock if scan else self._step_clock
        self._ema_scores[key] = score
        self._last_touch[key] = stamp
        heapq.heappush(self._evict_heap, (score, stamp, key))
        if len(self._evict_heap) > max(64, self.capacity * 4):
            self._compact_heap()

    def _compact_heap(self) -> None:
        self._evict_heap = [
            (self._ema_scores.get(k, 0.0), self._last_touch.get(k, 0), k)
            for k in self._key_to_slot
            if k not in self._owned
        ]
        heapq.heapify(self._evict_heap)

    def _select_victim_slot(
        self,
        protect: set[tuple[int, int]] | None = None,
        *,
        update_slot_table: bool = True,
    ) -> int:
        if self._free_slots:
            return self._free_slots.pop()
        victim_key: tuple[int, int] | None = None
        deferred: list[tuple[float, int, tuple[int, int]]] = []
        heap = self._evict_heap
        key_to_slot = self._key_to_slot
        ema_scores = self._ema_scores
        last_touch = self._last_touch
        pinned = self._pinned
        while heap:
            score, touch, key = heapq.heappop(heap)
            if key not in key_to_slot:
                continue
            if ema_scores.get(key, 0.0) != score or last_touch.get(key, 0) != touch:
                continue
            if key in pinned or (protect is not None and key in protect):
                deferred.append((score, touch, key))
                continue
            victim_key = key
            break
        for item in deferred:
            heapq.heappush(heap, item)
        if victim_key is None:
            # Fallback scan in case heap lacked an untouched entry.
            victim_rank: tuple[float, int] | None = None
            for key in key_to_slot:
                if key in pinned or key in self._owned:
                    continue
                if protect is not None and key in protect:
                    continue
                rank = (ema_scores.get(key, 0.0), last_touch.get(key, 0))
                if victim_rank is None or rank < victim_rank:
                    victim_rank = rank
                    victim_key = key
        if victim_key is None:
            raise RuntimeError("all slots in PagedExpertPool are pinned or protected")
        slot = key_to_slot.pop(victim_key)
        self._slot_to_key.pop(slot, None)
        if update_slot_table:
            self.slot_table[victim_key[0], victim_key[1]] = 0
        else:
            self._slot_table_dirty = True
        self._evictions += 1
        return slot

    def _copy_slots_from_slab(
        self,
        slots: Sequence[int],
        expert_ids: Sequence[int],
        host_slab: torch.Tensor,
        *,
        on_dma_stream: bool,
    ) -> None:
        slab = self._slab
        if slab is None:
            raise RuntimeError("Contiguous device slab is unavailable")
        if not slots:
            return
        if on_dma_stream and self._dma_stream is not None:
            for slot in slots:
                self._slot_dma_events.pop(slot, None)
            stream_ptr = int(self._dma_stream.cuda_stream)
        else:
            if self._device.type == "cuda" and self._slot_dma_events:
                cur_stream = torch.cuda.current_stream(self._device)
                for slot in slots:
                    pending = self._slot_dma_events.pop(slot, None)
                    if pending is not None:
                        cur_stream.wait_event(pending)
            stream_ptr = int(torch.cuda.current_stream(self._device).cuda_stream)
        from ayaka.memory import _native_paged_pool as native_pool

        if native_pool.is_available() and native_pool.batch_copy_slabs(
            slab,
            host_slab,
            slots,
            expert_ids,
            slab_bytes=self._slab_bytes,
            stream_ptr=stream_ptr,
        ):
            return
        if on_dma_stream and self._dma_stream is not None:
            with torch.cuda.stream(self._dma_stream):
                for slot, eid in zip(slots, expert_ids, strict=True):
                    slab[slot].copy_(host_slab[eid], non_blocking=True)
        else:
            for slot, eid in zip(slots, expert_ids, strict=True):
                slab[slot].copy_(host_slab[eid], non_blocking=True)

    def _ensure_staging_ring(self) -> bool:
        """Lazily allocate a bounded pinned staging ring (<=96 MiB) for pageable/mmap DMA."""
        if self._device.type != "cuda":
            return False
        if self._staging_gu is not None:
            return True
        depth = max(2, min(16, _STAGING_RING_MAX_BYTES // max(self.bytes_per_slot, 1)))
        slot_dtype = self.gate_up.dtype
        try:
            gu = torch.empty(
                (depth, *self.gate_up.shape[1:]), dtype=slot_dtype, device="cpu", pin_memory=True
            )
            dn = torch.empty(
                (depth, *self.down.shape[1:]), dtype=slot_dtype, device="cpu", pin_memory=True
            )
            if not (gu.is_pinned() and dn.is_pinned()):
                return False
            gu_s = dn_s = None
            if self.fp8 and self.gate_up_scale is not None and self.down_scale is not None:
                gu_s = torch.empty(
                    (depth, *self.gate_up_scale.shape[1:]),
                    dtype=torch.float32,
                    device="cpu",
                    pin_memory=True,
                )
                dn_s = torch.empty(
                    (depth, *self.down_scale.shape[1:]),
                    dtype=torch.float32,
                    device="cpu",
                    pin_memory=True,
                )
        except RuntimeError:
            return False
        self._staging_depth = depth
        self._staging_cursor = 0
        self._staging_gu = gu
        self._staging_dn = dn
        self._staging_gu_scale = gu_s
        self._staging_dn_scale = dn_s
        self._staging_events = [torch.cuda.Event() for _ in range(depth)]
        self._staging_recorded = [False] * depth
        return True

    @property
    def staging_ring_bytes(self) -> int:
        """Bytes currently allocated by the bounded pinned staging ring (0 until needed)."""
        total = 0
        for buf in (
            self._staging_gu,
            self._staging_dn,
            self._staging_gu_scale,
            self._staging_dn_scale,
        ):
            if buf is not None:
                total += buf.nbytes
        return total

    def _copy_into_slot(
        self,
        slot: int,
        layer_idx: int,
        expert_id: int,
        gate_up_host: torch.Tensor,
        down_host: torch.Tensor,
        *,
        on_dma_stream: bool,
        scales: tuple[torch.Tensor, torch.Tensor] | None = None,
        update_slot_table: bool = True,
    ) -> None:
        if self._source is not None:
            self._copy_from_source(slot, layer_idx, expert_id, on_dma_stream=on_dma_stream)
            self._slot_table_dirty = True
            return
        needs_staging = (
            self._device.type == "cuda"
            and not (gate_up_host.is_pinned() and down_host.is_pinned())
            and self._ensure_staging_ring()
        )
        if needs_staging and self._staging_gu is not None and self._staging_dn is not None:
            idx = self._staging_cursor
            self._staging_cursor = (idx + 1) % self._staging_depth
            if self._staging_recorded[idx]:
                self._staging_events[idx].synchronize()
            self._staging_gu[idx].copy_(gate_up_host[expert_id])
            self._staging_dn[idx].copy_(down_host[expert_id])
            src_gu = self._staging_gu[idx]
            src_dn = self._staging_dn[idx]
            src_scales: tuple[torch.Tensor, torch.Tensor] | None = None
            if (
                self.fp8
                and scales is not None
                and self._staging_gu_scale is not None
                and self._staging_dn_scale is not None
            ):
                self._staging_gu_scale[idx].copy_(scales[0][expert_id])
                self._staging_dn_scale[idx].copy_(scales[1][expert_id])
                src_scales = (self._staging_gu_scale[idx], self._staging_dn_scale[idx])
            self.staged_copies += 1
        else:
            idx = -1
            src_gu = gate_up_host[expert_id]
            src_dn = down_host[expert_id]
            src_scales = (
                (scales[0][expert_id], scales[1][expert_id]) if scales is not None else None
            )

        def _do_copy() -> None:
            self.gate_up[slot].copy_(src_gu, non_blocking=True)
            self.down[slot].copy_(src_dn, non_blocking=True)
            if (
                self.fp8
                and src_scales is not None
                and self.gate_up_scale is not None
                and self.down_scale is not None
            ):
                self.gate_up_scale[slot].copy_(src_scales[0], non_blocking=True)
                self.down_scale[slot].copy_(src_scales[1], non_blocking=True)

        if on_dma_stream and self._dma_stream is not None:
            self._slot_dma_events.pop(slot, None)
            with torch.cuda.stream(self._dma_stream):
                _do_copy()
                if idx >= 0:
                    self._staging_events[idx].record(self._dma_stream)
                    self._staging_recorded[idx] = True
        else:
            if self._device.type == "cuda":
                pending = self._slot_dma_events.pop(slot, None)
                if pending is not None:
                    torch.cuda.current_stream(self._device).wait_event(pending)
            _do_copy()
            if idx >= 0 and self._device.type == "cuda":
                self._staging_events[idx].record(torch.cuda.current_stream(self._device))
                self._staging_recorded[idx] = True
        if update_slot_table:
            self.slot_table[layer_idx, expert_id] = slot
        else:
            self._slot_table_dirty = True

    def _copy_from_source(
        self, slot: int, layer_idx: int, expert_id: int, *, on_dma_stream: bool
    ) -> None:
        """Queue the copy of an expert the pool does not own into ``slot``."""
        source, slab, ring = self._source, self._slab, self._ring
        if source is None or slab is None:
            raise RuntimeError("the pool has no expert source")
        if ring is None:  # the pool is in host memory
            source.read_expert(layer_idx, expert_id, slab[slot])
            return
        index, staged = ring.acquire()
        source.read_expert(layer_idx, expert_id, staged)
        pending = self._slot_dma_events.pop(slot, None)
        stream: Any = self._dma_stream
        if not on_dma_stream or stream is None:
            stream = torch.cuda.current_stream(self._device)
            if pending is not None:
                stream.wait_event(pending)
        with torch.cuda.stream(stream):
            slab[slot].copy_(staged, non_blocking=True)
        ring.submitted(index, stream)
        self.staged_copies += 1

    def _discard(self, keys: Sequence[tuple[int, int]], slot: int | None) -> None:
        """Forget copies that a failed read left half done, and free their slots."""
        for key in keys:
            lost = self._key_to_slot.pop(key)
            self._slot_to_key.pop(lost, None)
            self._free_slots.append(lost)
        if slot is not None:
            self._free_slots.append(slot)
        if self._dma_stream is not None:
            self._dma_stream.synchronize()

    def _validate_host(
        self,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        scales: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        """Validate the entire source before a cache hit, eviction or DMA."""
        if self.fp8 and (scales is None or len(scales) != 2):
            raise ValueError("FP8 experts require both gate/up and down scales")
        if not self.fp8 and scales is not None:
            raise ValueError("scales are only valid for FP8 experts")
        for i, (weight, slots) in enumerate(((gate_up, self.gate_up), (down, self.down))):
            shape = (self.num_experts, *slots.shape[1:])
            if weight.shape != shape or weight.dtype != slots.dtype or weight.device.type != "cpu":
                raise ValueError(
                    f"expected host expert weights of shape {shape} and dtype {slots.dtype}"
                )
            if scales is not None:
                scale = scales[i]
                expected = (self.num_experts, shape[1] // 128, shape[2] // 128)
                if (
                    scale.device.type != "cpu"
                    or scale.dtype != torch.float32
                    or scale.shape != expected
                ):
                    raise ValueError(f"expected host float32 FP8 scales of shape {expected}")

    def stage_experts(
        self,
        layer_idx: int,
        expert_ids: Sequence[int],
        gate_up_host: torch.Tensor,
        down_host: torch.Tensor,
        *,
        pin: bool = False,
        async_dma: bool = False,
        scales: tuple[torch.Tensor, torch.Tensor] | None = None,
        host_slab: torch.Tensor | None = None,
    ) -> int:
        """Load missing experts for ``layer_idx`` into VRAM slots and update ``slot_table``.

        When ``async_dma=True`` on CUDA, copies run on the dedicated DMA stream and record a
        completion event waited on by :meth:`wait_layer`, overlapping Layer ``L+1`` PCIe H2D
        with Layer ``L`` GPU compute.
        """
        self._ensure_python_state()
        self._validate_layer(layer_idx)
        if self._source is None:
            self._validate_host(gate_up_host, down_host, scales)
        can_batch_slab = (
            host_slab is not None and self._slab is not None and self._device.type == "cuda"
        )
        if host_slab is not None and self._device.type == "cuda":
            _validate_host_slab(host_slab, self.num_experts, self._slab_bytes)
        unique_ids = list(dict.fromkeys(int(e) for e in expert_ids))
        if any(not 0 <= eid < self.num_experts for eid in unique_ids):
            raise ValueError("expert_id out of range")
        protect = {(layer_idx, e) for e in unique_ids}
        if not self._fits(protect):
            raise RuntimeError("insufficient unpinned expert slots")
        if not async_dma and self._device.type == "cuda":
            self.wait_layer(layer_idx)
        copied_slots: list[int] = []
        copied_eids: list[int] = []
        waited_compute = False
        for expert_id in unique_ids:
            key = (layer_idx, expert_id)
            if key in self._key_to_slot:
                if not async_dma and self._device.type == "cuda":
                    pending = self._slot_dma_events.pop(self._key_to_slot[key], None)
                    if pending is not None:
                        torch.cuda.current_stream(self._device).wait_event(pending)
                self._touch(key)
                if pin:
                    self._pinned.add(key)
                continue
            evictions_before = self._evictions
            slot = self._select_victim_slot(protect=protect)
            if (
                async_dma
                and self._dma_stream is not None
                and self._evictions > evictions_before
                and not waited_compute
            ):
                self._compute_event.record(torch.cuda.current_stream(self._device))
                self._dma_stream.wait_event(self._compute_event)
                waited_compute = True
            if not can_batch_slab:
                self._copy_into_slot(
                    slot,
                    layer_idx,
                    expert_id,
                    gate_up_host,
                    down_host,
                    on_dma_stream=async_dma,
                    scales=scales,
                )
            else:
                self.slot_table[layer_idx, expert_id] = slot
            self._key_to_slot[key] = slot
            self._slot_to_key[slot] = key
            self._touch(key)
            if pin:
                self._pinned.add(key)
            copied_slots.append(slot)
            copied_eids.append(expert_id)
        if can_batch_slab and copied_slots and host_slab is not None:
            self._copy_slots_from_slab(
                copied_slots,
                copied_eids,
                host_slab,
                on_dma_stream=async_dma,
            )
        uploaded = len(copied_slots)
        if uploaded > 0 and async_dma and self._dma_stream is not None:
            ev = torch.cuda.Event()
            ev.record(self._dma_stream)
            prev_ev = self._layer_events.get(layer_idx)
            self._layer_events[layer_idx] = ev
            if prev_ev is not None:
                for s, sev in list(self._slot_dma_events.items()):
                    if sev is prev_ev:
                        self._slot_dma_events[s] = ev
            for s in copied_slots:
                self._slot_dma_events[s] = ev
            self.prefetches += uploaded
        elif uploaded > 0 and async_dma:
            self.prefetches += uploaded
        return uploaded

    def prefetch_layer(
        self,
        layer_idx: int,
        expert_ids: Sequence[int],
        gate_up_host: torch.Tensor,
        down_host: torch.Tensor,
        *,
        scales: tuple[torch.Tensor, torch.Tensor] | None = None,
        host_slab: torch.Tensor | None = None,
    ) -> int:
        """Asynchronously prefetch predicted/hot experts for ``layer_idx`` on the DMA stream."""
        return self.stage_experts(
            layer_idx,
            expert_ids,
            gate_up_host,
            down_host,
            pin=False,
            async_dma=True,
            scales=scales,
            host_slab=host_slab,
        )

    def prefetch_next_layer(
        self,
        next_layer_idx: int,
        hidden_l: torch.Tensor,
        next_router_weight: torch.Tensor,
        gate_up_host: torch.Tensor,
        down_host: torch.Tensor,
        *,
        top_k: int,
        prefetch_extra: int = 2,
        scales: tuple[torch.Tensor, torch.Tensor] | None = None,
        host_slab: torch.Tensor | None = None,
    ) -> int:
        """Predict Layer ``L + 1`` routed experts via ``gate_{L+1}(h_L)`` and prefetch on DMA."""
        if self.copy_slots < max(2, top_k * 2) or not 0 <= next_layer_idx < self.num_layers:
            return 0
        with torch.no_grad():
            logits = torch.matmul(hidden_l.to(next_router_weight.dtype), next_router_weight.t())
            k_sel = min(self.num_experts, top_k + max(0, prefetch_extra))
            _, top_ids = torch.topk(logits, k=k_sel, dim=-1)
            raw_ids = cast("list[int]", top_ids.reshape(-1).detach().cpu().numpy().tolist())
            predicted = sorted({int(x) for x in raw_ids})
        max_prefetch = max(0, self.copy_slots - top_k)
        if not predicted or max_prefetch <= 0:
            return 0
        return self.prefetch_layer(
            next_layer_idx,
            predicted[:max_prefetch],
            gate_up_host,
            down_host,
            scales=scales,
            host_slab=host_slab,
        )

    def wait_layer(self, layer_idx: int) -> None:
        """Synchronize the current compute stream with any pending async DMA for ``layer_idx``."""
        ev = self._layer_events.pop(layer_idx, None)
        if ev is not None and self._device.type == "cuda":
            torch.cuda.current_stream(self._device).wait_event(ev)
            for s in [slot for slot, sev in self._slot_dma_events.items() if sev is ev]:
                del self._slot_dma_events[s]

    def unpin_layer(self, layer_idx: int) -> None:
        """Unpin all pinned experts belonging to ``layer_idx``."""
        self._ensure_python_state()
        self._pinned = {k for k in self._pinned if k[0] != layer_idx}

    def slot_of(self, layer_idx: int, expert_id: int) -> int:
        """Return host-known VRAM slot id (`1..capacity`) or `0` if absent."""
        self._ensure_python_state()
        return self._key_to_slot.get((layer_idx, expert_id), 0)

    def lookup_slots_in_graph(self, layer_idx: int, ids: torch.Tensor) -> torch.Tensor:
        """Pure-device CUDA-Graph-safe indirection ``ids -> slot_table[layer_idx, ids]``."""
        if self._cpp_active and not (ids.is_cuda and torch.cuda.is_current_stream_capturing()):
            self._ensure_python_state()
        if self._slot_table_dirty and not (
            ids.is_cuda and torch.cuda.is_current_stream_capturing()
        ):
            host_table = torch.zeros(
                (self.num_layers, self.num_experts), dtype=torch.int32, device="cpu"
            )
            for (l_idx, e_idx), s_idx in self._key_to_slot.items():
                host_table[l_idx, e_idx] = s_idx
            self.slot_table.copy_(host_table, non_blocking=True)
            self._slot_table_dirty = False
        return self.slot_table[layer_idx].index_select(0, ids.reshape(-1).long()).view_as(ids)

    def _assign_slots(
        self,
        layer_idx: int,
        routed: Sequence[int],
        gate_up_host: torch.Tensor,
        down_host: torch.Tensor,
        scales: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> list[int]:
        """The slot of every routed expert, after queueing the copies of the missing ones."""
        self._ensure_python_state()
        self.wait_layer(layer_idx)
        keys = [(layer_idx, expert_id) for expert_id in routed]
        protect = set(keys)
        if not self._fits(protect):
            raise RuntimeError("insufficient unpinned expert slots")
        missing: list[tuple[int, int]] = []
        for key in dict.fromkeys(keys):
            slot = self._key_to_slot.get(key)
            if self._source is not None:
                self._uses[key] = self._uses.get(key, 0) + 1
                self.owned_hits += key in self._owned
            if slot is None:
                missing.append(key)
                continue
            self._hits += 1
            self._touch(key)
            if self._slot_dma_events:
                pending = self._slot_dma_events.pop(slot, None)
                if pending is not None:
                    torch.cuda.current_stream(self._device).wait_event(pending)
        for key in missing:
            slot = self._select_victim_slot(protect=protect, update_slot_table=False)
            try:
                self._copy_into_slot(
                    slot,
                    layer_idx,
                    key[1],
                    gate_up_host,
                    down_host,
                    on_dma_stream=False,
                    scales=scales,
                    update_slot_table=False,
                )
            except BaseException:
                self._free_slots.append(slot)
                raise
            self._key_to_slot[key] = slot
            self._slot_to_key[slot] = key
            self._touch(key)
            self._misses += 1
        return [self._key_to_slot[key] for key in keys]

    def dispatch_split(
        self,
        layer_idx: int,
        rows: torch.Tensor,
        gate_up_host: torch.Tensor,
        down_host: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
        expert_rows_fn: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
        ],
        *,
        split: Callable[[Callable[[], None]], None],
        scales: tuple[torch.Tensor, torch.Tensor] | None = None,
        indexed_rows: _IndexedRows | None = None,
        host_slab: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The dispatch of a captured decode step: exact for any mix of hits and misses.

        The device work before ``split`` copies the routed expert ids to pinned host memory. The
        host work reads them, queues the copies of the missing experts and writes the slot of
        every route to pinned memory. The device work after ``split`` reads those slots, so the
        same graphs serve every routing. A padding row uses the zero-filled slot 0.
        """
        self._validate_layer(layer_idx)
        if self._source is None:
            self._validate_host(gate_up_host, down_host, scales)
        use_cpp_fast_path = (
            host_slab is not None
            and self._slab is not None
            and self._cpp_pool is not None
            and self._device.type == "cuda"
        )
        if use_cpp_fast_path and host_slab is not None:
            _validate_host_slab(host_slab, self.num_experts, self._slab_bytes)
        num_rows, top_k = ids.shape
        routes = num_rows * top_k
        routed = torch.empty(routes, dtype=torch.int32, pin_memory=True)
        chosen = torch.zeros(routes, dtype=torch.int32, pin_memory=True)
        routed_view, chosen_view = routed.numpy(), chosen.numpy()
        routed.copy_(ids.reshape(-1), non_blocking=True)

        if (
            use_cpp_fast_path
            and host_slab is not None
            and self._slab is not None
            and self._cpp_pool is not None
        ):
            routed_ptr = routed.data_ptr()
            chosen_ptr = chosen.data_ptr()
            dst_ptr = self._slab.data_ptr()
            src_ptr = host_slab.data_ptr()
            slab_bytes = self._slab_bytes
            cpp_pool = self._cpp_pool
            dev = self._device
            from ayaka.memory import _native_paged_pool as native_pool

            def stage() -> None:
                # Retain pinned/host slab owners in the closure so cached pointers stay valid.
                _owners = (routed_view, host_slab)
                self._routed_event.record()
                self._routed_event.synchronize()
                if not self._cpp_active:
                    self._ensure_cpp_state()
                elif self._layer_events or self._slot_dma_events:
                    cur = torch.cuda.current_stream(dev)
                    for ev in self._layer_events.values():
                        cur.wait_event(ev)
                    for ev in self._slot_dma_events.values():
                        cur.wait_event(ev)
                    self._layer_events.clear()
                    self._slot_dma_events.clear()
                active = min(self.graph_rows, num_rows) * top_k
                if active > 0:
                    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
                    rc = native_pool.paged_pool_assign_and_copy(
                        cpp_pool,
                        layer_idx,
                        routed_ptr,
                        active,
                        chosen_ptr,
                        dst_ptr,
                        src_ptr,
                        slab_bytes,
                        stream_ptr,
                    )
                    if rc != 0:
                        if rc == -2:
                            raise ValueError(f"expert ID outside [0, {self.num_experts})")
                        if rc == -3:
                            raise RuntimeError("insufficient unpinned expert slots")
                        raise RuntimeError(f"paged_pool_assign_and_copy failed with status {rc}")
                if active < routes:
                    chosen_view[active:] = 0
                del _owners

        else:

            def stage() -> None:
                self._routed_event.record()
                self._routed_event.synchronize()
                active = min(self.graph_rows, num_rows) * top_k
                chosen_view[:active] = self._assign_slots(
                    layer_idx, routed_view[:active].tolist(), gate_up_host, down_host, scales
                )
                chosen_view[active:] = 0

        split(stage)
        slots = chosen.to(self._device, non_blocking=True)
        values: torch.Tensor | None = None
        if indexed_rows is not None:
            tok_key = (num_rows, top_k)
            tok_ids = self._tok_ids_cache.get(tok_key)
            if tok_ids is None:
                base_rows = torch.arange(num_rows, dtype=torch.int32, device=self._device)
                tok_ids = base_rows.repeat_interleave(top_k)
                if not (self._device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
                    self._tok_ids_cache[tok_key] = tok_ids
            values = indexed_rows(
                rows,
                tok_ids,
                self.gate_up,
                self.down,
                slots,
                gate_up_scale=self.gate_up_scale,
                down_scale=self.down_scale,
            )
        if values is None:
            if self.fp8:
                raise RuntimeError("captured FP8 experts need the indexed Triton kernel")
            values = expert_rows_fn(
                rows.repeat_interleave(top_k, dim=0), self.gate_up, self.down, slots
            )
        return _weighted_expert_sum(values, weights, num_rows, top_k, rows.dtype)

    def _compute_cold_on_host_from_cpu(
        self,
        x_cpu: torch.Tensor,
        out_dtype: torch.dtype,
        out_device: torch.device,
        gate_up_host: torch.Tensor,
        down_host: torch.Tensor,
        expert_id: int,
        *,
        scales: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Evaluate a cold expert on host RAM from an already-transferred CPU activation."""
        w_gu = gate_up_host[expert_id]
        w_dn = down_host[expert_id]
        inner = self.intermediate_size
        if w_gu.dtype == torch.float8_e4m3fn and w_dn.dtype == torch.float8_e4m3fn:
            if scales is None:
                raise RuntimeError("FP8 cold host expert execution requires block scales")
            # Zero-copy AVX-512F / AVX2 block-128x128 FP8 GEMV directly from pinned host RAM
            hidden = cpu_fp8_block128_gemv(x_cpu, w_gu, scales[0][expert_id])
            act = functional.silu(hidden[..., :inner]) * hidden[..., inner:]
            out_cpu = cpu_fp8_block128_gemv(act, w_dn, scales[1][expert_id]).to(out_dtype)
        elif (
            w_gu.dtype == torch.bfloat16 and w_dn.dtype == torch.bfloat16 and has_native_cpu_simd()
        ):
            # Wave P3: Zero-copy AVX-512/AVX2 BF16 GEMV directly from pinned host RAM
            hidden = cpu_bf16_gemv(x_cpu, w_gu)
            act = functional.silu(hidden[..., :inner]) * hidden[..., inner:]
            out_cpu = cpu_bf16_gemv(act, w_dn).to(out_dtype)
        else:
            use_f32 = x_cpu.dtype in (torch.float16, torch.bfloat16)
            xh = x_cpu.float() if use_f32 else x_cpu
            gu_w = w_gu.float() if use_f32 else w_gu
            dn_w = w_dn.float() if use_f32 else w_dn
            hidden = functional.linear(xh, gu_w)
            act = functional.silu(hidden[..., :inner]) * hidden[..., inner:]
            out_cpu = functional.linear(act, dn_w).to(out_dtype)
        self.host_compute_calls += 1
        return out_cpu.to(out_device, non_blocking=True)

    def _compute_cold_on_host(
        self,
        rows_gpu: torch.Tensor,
        gate_up_host: torch.Tensor,
        down_host: torch.Tensor,
        expert_id: int,
        *,
        scales: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Evaluate a cold expert directly on host pinned RAM (saves 20+ MB PCIe transfer)."""
        x_cpu = rows_gpu.detach().to("cpu", non_blocking=False)
        return self._compute_cold_on_host_from_cpu(
            x_cpu,
            rows_gpu.dtype,
            rows_gpu.device,
            gate_up_host,
            down_host,
            expert_id,
            scales=scales,
        )

    def _dispatch_with_pure_cache(
        self,
        layer_idx: int,
        rows: torch.Tensor,
        gate_up_host: torch.Tensor,
        down_host: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
        expert_rows_fn: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
        ],
        *,
        scales: tuple[torch.Tensor, torch.Tensor] | None = None,
        indexed_rows: _IndexedRows | None = None,
        host_slab: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """GPU-resident S3-FIFO PureCache routing path (0 Python dict/heapq overhead on hits)."""
        self.wait_layer(layer_idx)
        num_rows, top_k = ids.shape
        flat_ids = ids.reshape(-1)
        res = self.route_with_pure_cache(layer_idx, flat_ids)
        slots = res.slots.to(torch.int32)
        hit_mask = res.is_hit.to(torch.bool)
        if not bool(hit_mask.all().item()):
            miss_mask = ~hit_mask
            miss_eids = cast("list[int]", flat_ids[miss_mask].detach().cpu().numpy().tolist())
            miss_slots = cast("list[int]", slots[miss_mask].detach().cpu().numpy().tolist())
            seen: set[int] = set()
            copy_slots: list[int] = []
            copy_eids: list[int] = []
            for eid, slot in zip(miss_eids, miss_slots, strict=True):
                if slot <= 0 or slot in seen:
                    continue
                seen.add(slot)
                copy_slots.append(slot)
                copy_eids.append(eid)
            can_batch_slab = (
                host_slab is not None and self._slab is not None and self._device.type == "cuda"
            )
            if can_batch_slab and host_slab is not None and copy_slots:
                self._copy_slots_from_slab(copy_slots, copy_eids, host_slab, on_dma_stream=False)
            else:
                for slot, eid in zip(copy_slots, copy_eids, strict=True):
                    self._copy_into_slot(
                        slot,
                        layer_idx,
                        eid,
                        gate_up_host,
                        down_host,
                        on_dma_stream=False,
                        scales=scales,
                        update_slot_table=False,
                    )
            self._misses += len(copy_slots)
            self._hits += max(0, int(res.is_hit.sum().item()))
            if int(res.num_evicted.item()) > 0:
                self._evictions += int(res.num_evicted.item())
        else:
            self._hits += int(flat_ids.numel())

        values: torch.Tensor | None = None
        if indexed_rows is not None and rows.is_cuda:
            tok_ids = torch.arange(
                num_rows, dtype=torch.int32, device=rows.device
            ).repeat_interleave(top_k)
            values = indexed_rows(
                rows,
                tok_ids,
                self.gate_up,
                self.down,
                slots,
                gate_up_scale=self.gate_up_scale,
                down_scale=self.down_scale,
            )
        if values is None:
            values = expert_rows_fn(
                rows.repeat_interleave(top_k, dim=0), self.gate_up, self.down, slots
            )
        return _weighted_expert_sum(values, weights, num_rows, top_k, rows.dtype)

    def dispatch_exact(
        self,
        layer_idx: int,
        rows: torch.Tensor,
        gate_up_host: torch.Tensor,
        down_host: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
        expert_rows_fn: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
        ],
        *,
        scales: tuple[torch.Tensor, torch.Tensor] | None = None,
        indexed_rows: _IndexedRows | None = None,
        grouped_rows: _GroupedRows | None = None,
        host_slab: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact MoE dispatch combining VRAM slot hits, LFU-evicted GPU misses, and optional
        Roofline host-CPU execution for cold low-batch experts.
        """
        self._ensure_python_state()
        self._validate_layer(layer_idx)
        if self._source is None:
            self._validate_host(gate_up_host, down_host, scales)
        if (
            self._pure_cache_routing
            and self._pure_cache is not None
            and not self._owned
            and not self._pinned
            and self._source is None
            and self.host_compute_max_rows == 0
            and ids.numel() <= self.capacity
        ):
            return self._dispatch_with_pure_cache(
                layer_idx,
                rows,
                gate_up_host,
                down_host,
                weights,
                ids,
                expert_rows_fn,
                scales=scales,
                indexed_rows=indexed_rows,
                host_slab=host_slab,
            )
        can_batch_slab = (
            host_slab is not None and self._slab is not None and self._device.type == "cuda"
        )
        if host_slab is not None and self._device.type == "cuda":
            _validate_host_slab(host_slab, self.num_experts, self._slab_bytes)
        self.wait_layer(layer_idx)
        num_rows, top_k = ids.shape
        each = rows.new_empty((ids.numel(), rows.shape[1]))

        positions: dict[int, list[int]] = {}
        routed: list[int] = ids.flatten().cpu().numpy().tolist()
        for flat_idx, expert_id in enumerate(routed):
            if not 0 <= expert_id < self.num_experts:
                raise ValueError(f"expert ID {expert_id} outside [0, {self.num_experts})")
            positions.setdefault(expert_id, []).append(flat_idx)

        scan = 2 * len(positions) >= self.num_experts  # a prompt chunk; see _touch
        hits: list[int] = []
        cold_host: list[int] = []
        gpu_misses: list[int] = []
        for expert_id, pos_list in positions.items():
            key = (layer_idx, expert_id)
            if key in self._key_to_slot:
                self._touch(key, scan=scan)
                hits.append(expert_id)
            elif (
                self.host_compute_max_rows > 0
                and len(pos_list) <= self.host_compute_max_rows
                and self._source is None
                and (not self.fp8 or scales is not None)
            ):
                cold_host.append(expert_id)
                self._misses += 1
            else:
                gpu_misses.append(expert_id)

        self._hits += len(hits)
        if self._source is not None and not scan:
            for expert_id in positions:
                key = (layer_idx, expert_id)
                self._uses[key] = self._uses.get(key, 0) + 1
        if self._owned:
            self.owned_hits += sum((layer_idx, expert_id) in self._owned for expert_id in hits)
        # Choose kernel/execution path once per layer call so hits vs async DMA miss chunks
        # never switch kernels mid-layer and drift numerically across cache states.
        layer_avg_per_expert = ids.numel() / max(len(positions), 1)
        use_indexed_layer = (
            indexed_rows is not None
            and rows.is_cuda
            and layer_avg_per_expert <= _INDEXED_MAX_ROUTES_PER_EXPERT
        )
        use_in_place_layer = ids.numel() > _GATHER_MAX_ROUTES

        def _dequant_slot(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            m, n = scale.shape
            return (
                (weight.view(m, 128, n, 128).float() * scale[:, None, :, None])
                .reshape(weight.shape)
                .to(rows.dtype)
            )

        def _run_gpu_group(experts_group: Sequence[int]) -> None:
            if rows.is_cuda and self._slot_dma_events:
                cur_stream = torch.cuda.current_stream(rows.device)
                for eid in experts_group:
                    slot = self._key_to_slot[layer_idx, eid]
                    ev = self._slot_dma_events.pop(slot, None)
                    if ev is not None:
                        cur_stream.wait_event(ev)
            flat_indices: list[int] = []
            slot_ids: list[int] = []
            for eid in experts_group:
                slot = self._key_to_slot[layer_idx, eid]
                p_list = positions[eid]
                flat_indices.extend(p_list)
                slot_ids.extend([slot] * len(p_list))
            if not flat_indices:
                return
            # Zero-copy Triton indexed kernel for decode / low-reuse batches (eliminates VRAM copy).
            if use_indexed_layer and indexed_rows is not None:
                idx_t = torch.tensor(flat_indices, dtype=torch.long, device=rows.device)
                slot_t = torch.tensor(slot_ids, dtype=torch.int32, device=rows.device)
                tok_t = idx_t // top_k
                vals = indexed_rows(
                    rows,
                    tok_t,
                    self.gate_up,
                    self.down,
                    slot_t,
                    gate_up_scale=self.gate_up_scale,
                    down_scale=self.down_scale,
                )
                if vals is not None:
                    each.index_copy_(0, idx_t, vals)
                    return

            if self.fp8:
                gu_scale = self.gate_up_scale
                dn_scale = self.down_scale
                if gu_scale is None or dn_scale is None:
                    raise RuntimeError("FP8 PagedExpertPool missing block scale buffers")
                if grouped_rows is not None and rows.is_cuda:
                    # Prefill: two launches for the group, on the weights where they lie.
                    tiles: list[tuple[int, int, int]] = []
                    first = 0
                    for eid in experts_group:
                        slot = self._key_to_slot[layer_idx, eid]
                        stop = first + len(positions[eid])
                        tiles.extend(
                            (slot, at, min(_TILE_ROWS, stop - at))
                            for at in range(first, stop, _TILE_ROWS)
                        )
                        first = stop
                    order = torch.tensor(flat_indices, dtype=torch.int32, device=rows.device)
                    vals = grouped_rows(
                        rows,
                        order // top_k,
                        torch.tensor(tiles, dtype=torch.int32, device=rows.device),
                        self.gate_up,
                        self.down,
                        gu_scale,
                        dn_scale,
                    )
                    if vals is not None:
                        each.index_copy_(0, order.long(), vals)
                        return
                inner = self.intermediate_size
                for eid in experts_group:
                    slot = self._key_to_slot[layer_idx, eid]
                    p_list = positions[eid]
                    sub_idx = torch.tensor(p_list, dtype=torch.long, device=rows.device)
                    gu_w = _dequant_slot(self.gate_up[slot], gu_scale[slot])
                    dn_w = _dequant_slot(self.down[slot], dn_scale[slot])
                    hidden = functional.linear(rows[sub_idx // top_k], gu_w)
                    act = functional.silu(hidden[..., :inner]) * hidden[..., inner:]
                    each.index_copy_(0, sub_idx, functional.linear(act, dn_w))
                return
            if use_in_place_layer:
                # Prefill: gathering would copy an expert's weights once per route. Multiply each
                # expert's rows in place instead, as the backend does with resident experts.
                inner = self.intermediate_size
                order = torch.tensor(flat_indices, dtype=torch.long, device=rows.device)
                taken = rows[order // top_k]
                start = 0
                for eid in experts_group:
                    slot = self._key_to_slot[layer_idx, eid]
                    stop = start + len(positions[eid])
                    hidden = functional.linear(taken[start:stop], self.gate_up[slot])
                    act = functional.silu(hidden[..., :inner]) * hidden[..., inner:]
                    each.index_copy_(0, order[start:stop], functional.linear(act, self.down[slot]))
                    start = stop
                return
            idx_t = torch.tensor(flat_indices, dtype=torch.long, device=rows.device)
            slot_t = torch.tensor(slot_ids, dtype=torch.int32, device=rows.device)
            chunk = min(self.capacity, _GATHER_MAX_ROUTES)
            for start in range(0, slot_t.numel(), chunk):
                sub_idx = idx_t[start : start + chunk]
                sub_slot = slot_t[start : start + chunk]
                if self._source is not None and sub_idx.numel() == 1:
                    # A batch of one runs as a matrix-vector product, which rounds differently.
                    # Which experts end up alone depends on what the pool holds, so compute the
                    # route twice: the result then does not depend on the state of the pool.
                    pair = expert_rows_fn(
                        rows[(sub_idx // top_k).expand(2)],
                        self.gate_up,
                        self.down,
                        sub_slot.expand(2),
                    )
                    each.index_copy_(0, sub_idx, pair[:1])
                    continue
                vals = expert_rows_fn(rows[sub_idx // top_k], self.gate_up, self.down, sub_slot)
                each.index_copy_(0, sub_idx, vals)

        def _stage_miss_chunk(
            chunk_ids: Sequence[int],
            *,
            protect: set[tuple[int, int]],
            on_dma: bool,
            ev_slot: int = 0,
        ) -> Any:
            staged_slots: list[int] = []
            staged_eids: list[int] = []
            staged_keys: list[tuple[int, int]] = []
            for eid in chunk_ids:
                key = (layer_idx, eid)
                if key not in self._key_to_slot:
                    slot = self._select_victim_slot(protect=protect, update_slot_table=False)
                    if not can_batch_slab:
                        try:
                            self._copy_into_slot(
                                slot,
                                layer_idx,
                                eid,
                                gate_up_host,
                                down_host,
                                on_dma_stream=on_dma,
                                scales=scales,
                                update_slot_table=False,
                            )
                        except BaseException:
                            self._discard(staged_keys, slot)
                            raise
                        staged_keys.append(key)
                    else:
                        staged_slots.append(slot)
                        staged_eids.append(eid)
                        self._slot_table_dirty = True
                    self._key_to_slot[key] = slot
                    self._slot_to_key[slot] = key
                    self._touch(key, scan=scan)
                    self._misses += 1
            if staged_slots and host_slab is not None:
                self._copy_slots_from_slab(
                    staged_slots,
                    staged_eids,
                    host_slab,
                    on_dma_stream=on_dma,
                )
            if on_dma and self._dma_stream is not None:
                ev = self._dma_events[ev_slot & 1]
                ev.record(self._dma_stream)
                return ev
            return None

        unpinned_cap = self.capacity - len(self._pinned) - len(self._owned)
        host_dma_capable = (
            self._source is not None
            or (gate_up_host.is_pinned() and down_host.is_pinned())
            or (rows.is_cuda and self._ensure_staging_ring())
        )
        use_async_dma = (
            self._dma_stream is not None
            and rows.is_cuda
            and bool(gpu_misses)
            and self.capacity >= 4
            and unpinned_cap >= 2
            and host_dma_capable
        )
        # Pre-stage tiny activation rows for CPU cold experts BEFORE launching GPU hits/DMA,
        # so CPU AVX-512 GEMV overlaps directly with asynchronous GPU hit compute & H2D DMA.
        cold_prepared: list[tuple[int, list[int], torch.Tensor]] = []
        if cold_host:
            rows_cpu = rows.detach().to("cpu", non_blocking=False)
            for eid in cold_host:
                pos_list = positions[eid]
                tok_indices = [p // top_k for p in pos_list]
                cold_prepared.append((eid, pos_list, rows_cpu[tok_indices]))

        def _run_cold_host_overlapped() -> None:
            for eid, pos_list, x_cpu in cold_prepared:
                idx_t = torch.tensor(pos_list, dtype=torch.long, device=rows.device)
                vals = self._compute_cold_on_host_from_cpu(
                    x_cpu,
                    rows.dtype,
                    rows.device,
                    gate_up_host,
                    down_host,
                    eid,
                    scales=scales,
                )
                each.index_copy_(0, idx_t, vals)

        # Keep a single token's routes in one batch whenever they fit. Splitting
        # hits from misses changes a top-2 BMM into two GEMVs with different
        # FP16 rounding. Stage on the compute stream before reading any slot.
        route_protect = {(layer_idx, e) for e in positions}
        if (
            rows.is_cuda
            and num_rows == 1
            and not self.fp8
            and not cold_host
            and top_k <= 32
            and self._fits(route_protect)
        ):
            _stage_miss_chunk(gpu_misses, protect=route_protect, on_dma=False)
            _run_gpu_group(list(positions))
        elif use_async_dma and self._dma_stream is not None:
            compute_stream = torch.cuda.current_stream(rows.device)
            dma_stream = self._dma_stream
            chunk_size = min(16, max(1, unpinned_cap // 2))
            miss_chunks = [list(c) for c in batched(gpu_misses, chunk_size, strict=False)]
            # Protect all resident hit slots if they fit alongside chunk 0 and pinned slots.
            hit_keys = {(layer_idx, e) for e in hits}
            miss0_keys = {(layer_idx, e) for e in miss_chunks[0]}
            hit_protect: set[tuple[int, int]] = (
                hit_keys if self._fits(hit_keys | miss0_keys) else set()
            )
            if hits and not hit_protect:
                _run_gpu_group(hits)
                hits_ran = True
            else:
                hits_ran = False

            prev_done = self._compute_event
            prev_done.record(compute_stream)
            dma_stream.wait_event(prev_done)
            ready_ev = _stage_miss_chunk(
                miss_chunks[0],
                protect=hit_protect | {(layer_idx, e) for e in miss_chunks[0]},
                on_dma=True,
                ev_slot=0,
            )
            if hits and not hits_ran:
                # Overlap hit compute on compute_stream with miss_chunks[0] H2D DMA!
                _run_gpu_group(hits)
                prev_done.record(compute_stream)

            # Overlap CPU AVX-512 cold-expert compute while GPU executes hits & miss_chunks[0] DMA!
            if cold_prepared:
                _run_cold_host_overlapped()

            for idx, group in enumerate(miss_chunks):
                if ready_ev is not None:
                    compute_stream.wait_event(ready_ev)
                next_ready = None
                if idx + 1 < len(miss_chunks):
                    nxt = miss_chunks[idx + 1]
                    dma_stream.wait_event(prev_done)
                    next_ready = _stage_miss_chunk(
                        nxt,
                        protect={(layer_idx, e) for e in group} | {(layer_idx, e) for e in nxt},
                        on_dma=True,
                        ev_slot=idx + 1,
                    )
                _run_gpu_group(group)
                prev_done.record(compute_stream)
                ready_ev = next_ready
        else:
            if hits:
                _run_gpu_group(hits)

            # GPU hit kernels execute asynchronously while CPU computes cold_host via AVX-512!
            if cold_prepared:
                _run_cold_host_overlapped()

            if gpu_misses:
                batch_cap = max(1, unpinned_cap)
                for group in batched(gpu_misses, batch_cap, strict=False):
                    protect = {(layer_idx, e) for e in group}
                    _stage_miss_chunk(group, protect=protect, on_dma=False)
                    _run_gpu_group(group)

        return _weighted_expert_sum(each, weights, num_rows, top_k, rows.dtype)


def _bind_fused_weighted_sum() -> Any:
    import ctypes

    from ayaka.utils.native_lib import load_native_kernels

    lib = load_native_kernels()
    if lib is None or not hasattr(lib, "ayaka_fused_moe_weighted_sum"):
        return None
    fn = lib.ayaka_fused_moe_weighted_sum
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    fn.argtypes = [vp, vp, vp, i32, i32, i32, i32, vp]
    fn.restype = i32
    return fn


def _weighted_expert_sum(
    values: torch.Tensor,
    weights: torch.Tensor,
    num_rows: int,
    top_k: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if (
        values.is_cuda
        and values.dtype == out_dtype
        and values.ndim == 2
        and weights.ndim == 2
        and weights.dtype == torch.float32
        and weights.is_contiguous()
        and top_k > 0
        and values.shape[0] == num_rows * top_k
        and weights.shape == (num_rows, top_k)
    ):
        fn = _bind_fused_weighted_sum()
        # AyakaDType in csrc/include/ayaka_kernels.h: BF16 = 0, FP16 = 1, FP32 = 2.
        dtype_code = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}.get(out_dtype, -1)
        if fn is not None and dtype_code >= 0:
            import ctypes

            vals_c = values if values.is_contiguous() else values.contiguous()
            out = torch.empty((num_rows, values.shape[-1]), dtype=out_dtype, device=values.device)
            stream_ptr = int(torch.cuda.current_stream(values.device).cuda_stream)
            rc = int(
                fn(
                    ctypes.c_void_p(vals_c.data_ptr()),
                    ctypes.c_void_p(weights.data_ptr()),
                    ctypes.c_void_p(out.data_ptr()),
                    num_rows,
                    top_k,
                    int(values.shape[-1]),
                    dtype_code,
                    ctypes.c_void_p(stream_ptr),
                )
            )
            if rc == 0:
                return out
    ordered = values.float().view(num_rows, top_k, values.shape[-1])
    return (ordered * weights.unsqueeze(-1)).sum(dim=1).to(out_dtype)
