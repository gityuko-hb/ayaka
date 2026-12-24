"""One bounded LRU of immutable host experts shared by equal-shaped MoE layers."""

from __future__ import annotations

import heapq
from collections import OrderedDict
from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol

import torch
from torch.nn import functional

from ayaka.memory.cpu_simd import cpu_bf16_gemv, has_native_cpu_simd
from ayaka.memory.pure_cache import PureCache, PureCacheKind, PureCacheStepResult
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

__all__ = ["ExpertPool", "PagedExpertPool", "PagedExpertStats"]

#: Routes up to which the experts' weights are gathered into one batched product.
_GATHER_MAX_ROUTES: Final = 32
#: Mean routes per expert up to which an eager group runs in the indexed kernel.
_INDEXED_MAX_ROUTES_PER_EXPERT: Final = 2.0
#: Most rows of one expert that a program of the grouped FP8 kernels takes.
_TILE_ROWS: Final = 32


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
    lookahead_prefetches: int = 0
    admission_bypasses: int = 0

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
        fp8_host_compute_max_rows: int = 0,
        admission_min_hits: int = 1,
        prefill_lookahead_rows: int = 128,
        use_pure_cache: bool = True,
        fp8: bool = False,
    ) -> None:
        self.capacity = require_int(slots, "slots", minimum=1)
        self.num_layers = require_int(num_layers, "num_layers", minimum=1)
        self.num_experts = require_int(num_experts, "num_experts", minimum=1)
        self.hidden_size = require_int(hidden_size, "hidden_size", minimum=1)
        self.intermediate_size = require_int(intermediate_size, "intermediate_size", minimum=1)
        self.host_compute_max_rows = require_int(
            host_compute_max_rows, "host_compute_max_rows", minimum=0
        )
        self.fp8_host_compute_max_rows = require_int(
            fp8_host_compute_max_rows, "fp8_host_compute_max_rows", minimum=0
        )
        self.admission_min_hits = require_int(admission_min_hits, "admission_min_hits", minimum=1)
        self.prefill_lookahead_rows = require_int(
            prefill_lookahead_rows, "prefill_lookahead_rows", minimum=0
        )
        if not 0.0 < ema_decay <= 1.0:
            raise ValueError(f"ema_decay must be in (0, 1], got {ema_decay}")
        self._ema_decay = float(ema_decay)
        self.fp8 = bool(fp8)
        self.compute_dtype = dtype

        dev = torch.device(device)
        self._device = dev
        slot_dtype = torch.float8_e4m3fn if self.fp8 else dtype
        # Slot 0 is the zero-filled padding/miss sentinel; usable slots are 1..capacity.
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
            if self.hidden_size % 128 or self.intermediate_size % 128:
                raise ValueError("FP8 PagedExpertPool requires 128-aligned hidden/intermediate")
            self.gate_up_scale: torch.Tensor | None = torch.zeros(
                self.capacity + 1,
                (2 * self.intermediate_size) // 128,
                self.hidden_size // 128,
                dtype=torch.float32,
                device=dev,
            )
            self.down_scale: torch.Tensor | None = torch.zeros(
                self.capacity + 1,
                self.hidden_size // 128,
                self.intermediate_size // 128,
                dtype=torch.float32,
                device=dev,
            )
        else:
            self.gate_up_scale = None
            self.down_scale = None
        self.slot_table = torch.zeros(
            (self.num_layers, self.num_experts), dtype=torch.int32, device=dev
        )
        scale_nbytes = (
            (self.gate_up_scale.nbytes + self.down_scale.nbytes)
            if self.gate_up_scale is not None and self.down_scale is not None
            else 0
        )
        self.bytes_per_slot = (self.gate_up.nbytes + self.down.nbytes + scale_nbytes) // (
            self.capacity + 1
        )

        # Host-side bookkeeping synchronized with device slot_table.
        # When admission_min_hits > 1, reserve a small slice of top slots as transient scratch
        # slots so 1st-hit cold tail experts never evict warm resident experts from VRAM.
        scratch_count = (
            min(8, max(1, self.capacity // 16))
            if (self.admission_min_hits > 1 and self.capacity >= 4)
            else 0
        )
        self._resident_capacity = self.capacity - scratch_count
        self._scratch_slots: tuple[int, ...] = tuple(
            range(self._resident_capacity + 1, self.capacity + 1)
        )
        self._key_to_slot: dict[tuple[int, int], int] = {}
        self._slot_to_key: dict[int, tuple[int, int]] = {}
        self._free_slots: list[int] = list(range(self._resident_capacity, 0, -1))
        self._pinned: set[tuple[int, int]] = set()
        self._ema_scores: dict[tuple[int, int], float] = {}
        self._access_counts: dict[tuple[int, int], int] = {}
        self._step_clock = 0
        self._last_touch: dict[tuple[int, int], int] = {}
        self._evict_heap: list[tuple[float, int, tuple[int, int]]] = []
        self._slot_table_dirty = False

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
        self._pure_cache: PureCache | None = (
            PureCache(self.capacity, device=dev)
            if (use_pure_cache and self.capacity >= 2)
            else None
        )

        self.hits = 0
        self.misses = 0
        self.prefetches = 0
        self.evictions = 0
        self.host_compute_calls = 0
        self.lookahead_prefetches = 0
        self.admission_bypasses = 0

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def resident_capacity(self) -> int:
        """Usable resident cache slots excluding transient admission-filter scratch slots."""
        return self._resident_capacity

    @property
    def scratch_slots(self) -> tuple[int, ...]:
        """Physical slots reserved for transient 1-hit cold experts under admission filtering."""
        return self._scratch_slots

    @property
    def effective_host_compute_max_rows(self) -> int:
        """Active per-expert row threshold for host-CPU cold bypass in the pool's storage dtype."""
        return self.fp8_host_compute_max_rows if self.fp8 else self.host_compute_max_rows

    @property
    def uploaded_bytes(self) -> int:
        return (self.misses + self.prefetches) * self.bytes_per_slot

    def stats(self) -> PagedExpertStats:
        return PagedExpertStats(
            capacity=self.capacity,
            occupied_slots=len(self._key_to_slot),
            pinned_slots=len(self._pinned),
            hits=self.hits,
            misses=self.misses,
            prefetches=self.prefetches,
            evictions=self.evictions,
            host_compute_calls=self.host_compute_calls,
            uploaded_bytes=self.uploaded_bytes,
            lookahead_prefetches=self.lookahead_prefetches,
            admission_bypasses=self.admission_bypasses,
        )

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

    def clear(self) -> None:
        """Invalidate all slots (keeping fixed tensor addresses intact for CUDA Graphs)."""
        self._key_to_slot.clear()
        self._slot_to_key.clear()
        self._free_slots = list(range(self._resident_capacity, 0, -1))
        self._pinned.clear()
        self._ema_scores.clear()
        self._access_counts.clear()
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
        self.gate_up[0].zero_()
        self.down[0].zero_()
        if self._pure_cache is not None:
            self._pure_cache.reset()
        self.hits = self.misses = self.prefetches = self.evictions = self.host_compute_calls = 0
        self.lookahead_prefetches = self.admission_bypasses = 0

    def _validate_layer(self, layer_idx: int) -> None:
        if not 0 <= layer_idx < self.num_layers:
            raise ValueError(f"layer_idx {layer_idx} out of range [0, {self.num_layers})")

    def _touch(self, key: tuple[int, int]) -> None:
        self._step_clock += 1
        score = self._ema_scores.get(key, 0.0) * self._ema_decay + 1.0
        self._ema_scores[key] = score
        self._access_counts[key] = self._access_counts.get(key, 0) + 1
        self._last_touch[key] = self._step_clock
        heapq.heappush(self._evict_heap, (score, self._step_clock, key))
        if len(self._evict_heap) > max(64, self.capacity * 4):
            self._compact_heap()

    def _record_bypass_access(self, key: tuple[int, int]) -> None:
        """Record frequency of a bypassed cold expert without adding it to the resident heap."""
        self._step_clock += 1
        self._ema_scores[key] = self._ema_scores.get(key, 0.0) * self._ema_decay + 1.0
        self._access_counts[key] = self._access_counts.get(key, 0) + 1
        self._last_touch[key] = self._step_clock

    def _compact_heap(self) -> None:
        self._evict_heap = [
            (self._ema_scores.get(k, 0.0), self._last_touch.get(k, 0), k) for k in self._key_to_slot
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
                if key in pinned or (protect is not None and key in protect):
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
        self.evictions += 1
        return slot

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
        def _do_copy() -> None:
            self.gate_up[slot].copy_(gate_up_host[expert_id], non_blocking=True)
            self.down[slot].copy_(down_host[expert_id], non_blocking=True)
            if (
                self.fp8
                and scales is not None
                and self.gate_up_scale is not None
                and self.down_scale is not None
            ):
                self.gate_up_scale[slot].copy_(scales[0][expert_id], non_blocking=True)
                self.down_scale[slot].copy_(scales[1][expert_id], non_blocking=True)

        if on_dma_stream and self._dma_stream is not None:
            self._slot_dma_events.pop(slot, None)
            with torch.cuda.stream(self._dma_stream):
                _do_copy()
        else:
            if self._device.type == "cuda":
                pending = self._slot_dma_events.pop(slot, None)
                if pending is not None:
                    torch.cuda.current_stream(self._device).wait_event(pending)
            _do_copy()
        if update_slot_table:
            self.slot_table[layer_idx, expert_id] = slot
        else:
            self._slot_table_dirty = True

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
        protect_keys: set[tuple[int, int]] | None = None,
        defer_slot_table: bool = False,
    ) -> int:
        """Load missing experts for ``layer_idx`` into VRAM slots and update ``slot_table``.

        When ``async_dma=True`` on CUDA, copies run on the dedicated DMA stream and record a
        completion event waited on by :meth:`wait_layer`, overlapping Layer ``L+1`` PCIe H2D
        with Layer ``L`` GPU compute.
        """
        self._validate_layer(layer_idx)
        self._validate_host(gate_up_host, down_host, scales)
        unique_ids = list(dict.fromkeys(int(e) for e in expert_ids))
        if any(not 0 <= eid < self.num_experts for eid in unique_ids):
            raise ValueError("expert_id out of range")
        protect = {(layer_idx, e) for e in unique_ids}
        if protect_keys:
            protect |= protect_keys
        if len(protect | self._pinned) > self._resident_capacity:
            raise RuntimeError("insufficient unpinned expert slots")
        if not async_dma and self._device.type == "cuda":
            self.wait_layer(layer_idx)
        uploaded = 0
        copied_slots: list[int] = []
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
            evictions_before = self.evictions
            slot = self._select_victim_slot(protect=protect, update_slot_table=not defer_slot_table)
            if (
                async_dma
                and self._dma_stream is not None
                and self.evictions > evictions_before
                and not waited_compute
            ):
                self._compute_event.record(torch.cuda.current_stream(self._device))
                self._dma_stream.wait_event(self._compute_event)
                waited_compute = True
            self._copy_into_slot(
                slot,
                layer_idx,
                expert_id,
                gate_up_host,
                down_host,
                on_dma_stream=async_dma,
                scales=scales,
                update_slot_table=not defer_slot_table,
            )
            self._key_to_slot[key] = slot
            self._slot_to_key[slot] = key
            self._touch(key)
            if pin:
                self._pinned.add(key)
            copied_slots.append(slot)
            uploaded += 1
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
        )

    def prefetch_layer_missing(
        self,
        layer_idx: int,
        gate_up_host: torch.Tensor,
        down_host: torch.Tensor,
        *,
        scales: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_experts: int | None = None,
        protect_layer: int | None = None,
    ) -> int:
        """Asynchronously pre-stage missing experts of ``layer_idx`` for prefill lookahead.

        During large prefills (e.g. 2,044 tokens with top-8 of 256 experts), >99% of every
        layer's experts are guaranteed to be active. Pre-staging the next layer's missing
        experts onto the DMA stream overlaps PCIe H2D directly behind GDN/full-attention
        compute without evicting pinned or ``protect_layer`` slots.
        """
        self._validate_layer(layer_idx)
        missing = [e for e in range(self.num_experts) if (layer_idx, e) not in self._key_to_slot]
        if not missing:
            return 0
        extra_protect: set[tuple[int, int]] = set()
        if protect_layer is not None:
            extra_protect = {k for k in self._key_to_slot if k[0] == protect_layer}
        avail = max(0, self._resident_capacity - len(self._pinned | extra_protect))
        limit = min(len(missing), avail if max_experts is None else min(max_experts, avail))
        if limit <= 0:
            return 0
        uploaded = self.stage_experts(
            layer_idx,
            missing[:limit],
            gate_up_host,
            down_host,
            pin=False,
            async_dma=True,
            scales=scales,
            protect_keys=extra_protect,
            defer_slot_table=True,
        )
        self.lookahead_prefetches += uploaded
        return uploaded

    def wait_layer(self, layer_idx: int) -> None:
        """Synchronize the current compute stream with any pending async DMA for ``layer_idx``."""
        ev = self._layer_events.pop(layer_idx, None)
        if ev is not None and self._device.type == "cuda":
            torch.cuda.current_stream(self._device).wait_event(ev)
            for s in [slot for slot, sev in self._slot_dma_events.items() if sev is ev]:
                del self._slot_dma_events[s]

    def unpin_layer(self, layer_idx: int) -> None:
        """Unpin all pinned experts belonging to ``layer_idx``."""
        self._pinned = {k for k in self._pinned if k[0] != layer_idx}

    def slot_of(self, layer_idx: int, expert_id: int) -> int:
        """Return host-known VRAM slot id (`1..capacity`) or `0` if absent."""
        return self._key_to_slot.get((layer_idx, expert_id), 0)

    def lookup_slots_in_graph(self, layer_idx: int, ids: torch.Tensor) -> torch.Tensor:
        """Pure-device CUDA-Graph-safe indirection ``ids -> slot_table[layer_idx, ids]``."""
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
        *,
        on_dma_stream: bool = False,
    ) -> tuple[list[int], Any]:
        """The slot of every routed expert, after queueing the copies of the missing ones."""
        self.wait_layer(layer_idx)
        keys = [(layer_idx, expert_id) for expert_id in routed]
        unique_keys = list(dict.fromkeys(keys))
        protect = set(unique_keys)
        if len(protect | self._pinned) > self.capacity:
            raise RuntimeError("insufficient unpinned expert slots")

        missing: list[tuple[int, int]] = []
        for key in unique_keys:
            slot = self._key_to_slot.get(key)
            if slot is None:
                missing.append(key)
                continue
            self.hits += 1
            self._touch(key)
            if self._slot_dma_events:
                pending = self._slot_dma_events.pop(slot, None)
                if pending is not None:
                    torch.cuda.current_stream(self._device).wait_event(pending)

        use_dma = (
            on_dma_stream
            and bool(missing)
            and self._dma_stream is not None
            and self._device.type == "cuda"
        )
        if use_dma and self._dma_stream is not None:
            self._compute_event.record(torch.cuda.current_stream(self._device))
            self._dma_stream.wait_event(self._compute_event)

        transient_slots: dict[tuple[int, int], int] = {}
        scratch_cursor = 0
        for key in missing:
            can_bypass = (
                self.admission_min_hits > 1
                and scratch_cursor < len(self._scratch_slots)
                and not self._free_slots
                and (self._access_counts.get(key, 0) + 1) < self.admission_min_hits
            )
            if can_bypass:
                slot = self._scratch_slots[scratch_cursor]
                scratch_cursor += 1
                self._copy_into_slot(
                    slot,
                    layer_idx,
                    key[1],
                    gate_up_host,
                    down_host,
                    on_dma_stream=use_dma,
                    scales=scales,
                    update_slot_table=False,
                )
                self._record_bypass_access(key)
                transient_slots[key] = slot
                self.admission_bypasses += 1
                self.misses += 1
                continue
            slot = self._select_victim_slot(protect=protect, update_slot_table=False)
            self._copy_into_slot(
                slot,
                layer_idx,
                key[1],
                gate_up_host,
                down_host,
                on_dma_stream=use_dma,
                scales=scales,
                update_slot_table=False,
            )
            self._key_to_slot[key] = slot
            self._slot_to_key[slot] = key
            self._touch(key)
            self.misses += 1

        dma_ev: Any = None
        if use_dma:
            dma_ev = self._dma_events[0]
            dma_ev.record(self._dma_stream)
        resolved = [
            transient_slots[key] if key in transient_slots else self._key_to_slot[key]
            for key in keys
        ]
        return resolved, dma_ev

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
        shared_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """The dispatch of a captured decode step: exact for any mix of hits and misses.

        The device work before ``split`` copies the routed expert ids to pinned host memory. The
        host work reads them, queues the copies of the missing experts (on ``_dma_stream`` when
        ``shared_fn`` is provided so the resident shared expert runs concurrently on the compute
        stream!) and writes the slot of every route to pinned memory. The device work after
        ``split`` reads those slots, so the same graphs serve every routing. A padding row uses
        the zero-filled slot 0.
        """
        self._validate_layer(layer_idx)
        self._validate_host(gate_up_host, down_host, scales)
        num_rows, top_k = ids.shape
        routes = num_rows * top_k
        routed = torch.empty(routes, dtype=torch.int32, pin_memory=True)
        chosen = torch.zeros(routes, dtype=torch.int32, pin_memory=True)
        routed_view, chosen_view = routed.numpy(), chosen.numpy()
        routed.copy_(ids.reshape(-1), non_blocking=True)
        shared_buf: torch.Tensor | None = torch.empty_like(rows) if shared_fn is not None else None
        overlap_shared_dma = (
            shared_fn is not None
            and shared_buf is not None
            and self._dma_stream is not None
            and rows.is_cuda
            and gate_up_host.is_pinned()
            and down_host.is_pinned()
        )

        def stage() -> None:
            self._routed_event.record()
            self._routed_event.synchronize()
            active = min(self.graph_rows, num_rows) * top_k
            slots_list, dma_ev = self._assign_slots(
                layer_idx,
                routed_view[:active].tolist(),
                gate_up_host,
                down_host,
                scales,
                on_dma_stream=overlap_shared_dma,
            )
            chosen_view[:active] = slots_list
            chosen_view[active:] = 0
            if shared_fn is not None and shared_buf is not None:
                # Overlap resident shared-expert GPU compute with async PCIe miss DMA!
                shared_buf.copy_(shared_fn(rows))
            if dma_ev is not None:
                torch.cuda.current_stream(self._device).wait_event(dma_ev)

        split(stage)
        slots = chosen.to(self._device, non_blocking=True)
        values: torch.Tensor | None = None
        if indexed_rows is not None:
            values = indexed_rows(
                rows,
                torch.arange(num_rows, device=self._device).repeat_interleave(top_k),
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
        ordered = values.float().view(num_rows, top_k, rows.shape[1])
        routed_out = (ordered * weights.unsqueeze(-1)).sum(dim=1).to(rows.dtype)
        return routed_out if shared_buf is None else routed_out + shared_buf

    def _compute_cold_on_host(
        self,
        rows_gpu: torch.Tensor,
        gate_up_host: torch.Tensor,
        down_host: torch.Tensor,
        expert_id: int,
        *,
        scales: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Evaluate a cold expert directly on host RAM (saves PCIe weight transfer & eviction)."""
        x_cpu = rows_gpu.detach().to("cpu", non_blocking=False)
        w_gu = gate_up_host[expert_id]
        w_dn = down_host[expert_id]
        inner = self.intermediate_size
        if self.fp8:
            if scales is None:
                raise RuntimeError("FP8 host cold-expert compute requires block scales")
            gu_s = scales[0][expert_id]
            dn_s = scales[1][expert_id]
            gu_f = (
                w_gu.float().view(gu_s.shape[0], 128, gu_s.shape[1], 128) * gu_s[:, None, :, None]
            ).reshape(w_gu.shape)
            dn_f = (
                w_dn.float().view(dn_s.shape[0], 128, dn_s.shape[1], 128) * dn_s[:, None, :, None]
            ).reshape(w_dn.shape)
            hidden = functional.linear(x_cpu.float(), gu_f)
            act = functional.silu(hidden[..., :inner]) * hidden[..., inner:]
            out_cpu = functional.linear(act, dn_f).to(rows_gpu.dtype)
        elif (
            w_gu.dtype == torch.bfloat16 and w_dn.dtype == torch.bfloat16 and has_native_cpu_simd()
        ):
            # Wave P3: Zero-copy AVX-512/AVX2 BF16 GEMV directly from pinned host RAM
            hidden = cpu_bf16_gemv(x_cpu, w_gu)
            act = functional.silu(hidden[..., :inner]) * hidden[..., inner:]
            out_cpu = cpu_bf16_gemv(act, w_dn).to(rows_gpu.dtype)
        else:
            use_f32 = x_cpu.dtype in (torch.float16, torch.bfloat16)
            xh = x_cpu.float() if use_f32 else x_cpu
            gu_w = w_gu.float() if use_f32 else w_gu
            dn_w = w_dn.float() if use_f32 else w_dn
            hidden = functional.linear(xh, gu_w)
            act = functional.silu(hidden[..., :inner]) * hidden[..., inner:]
            out_cpu = functional.linear(act, dn_w).to(rows_gpu.dtype)
        self.host_compute_calls += 1
        return out_cpu.to(rows_gpu.device, non_blocking=True)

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
        shared_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Exact MoE dispatch combining VRAM slot hits, LFU-evicted GPU misses, optional
        frequency-gated 2-hit admission, shared-expert DMA overlap, and host-CPU cold bypass.
        """
        self._validate_layer(layer_idx)
        self._validate_host(gate_up_host, down_host, scales)
        self.wait_layer(layer_idx)
        num_rows, top_k = ids.shape
        each = rows.new_empty((ids.numel(), rows.shape[1]))

        positions: dict[int, list[int]] = {}
        routed: list[int] = ids.flatten().cpu().numpy().tolist()
        for flat_idx, expert_id in enumerate(routed):
            if not 0 <= expert_id < self.num_experts:
                raise ValueError(f"expert ID {expert_id} outside [0, {self.num_experts})")
            positions.setdefault(expert_id, []).append(flat_idx)

        effective_host_rows = self.effective_host_compute_max_rows
        hits: list[int] = []
        cold_host: list[int] = []
        scratch_misses: list[int] = []
        gpu_misses: list[int] = []
        for expert_id, pos_list in positions.items():
            key = (layer_idx, expert_id)
            if key in self._key_to_slot:
                self._touch(key)
                hits.append(expert_id)
            elif effective_host_rows > 0 and len(pos_list) <= effective_host_rows:
                cold_host.append(expert_id)
                self._record_bypass_access(key)
                self.misses += 1
            elif (
                self.admission_min_hits > 1
                and num_rows <= 4
                and len(scratch_misses) < len(self._scratch_slots)
                and not self._free_slots
                and (self._access_counts.get(key, 0) + 1) < self.admission_min_hits
            ):
                scratch_misses.append(expert_id)
                self._record_bypass_access(key)
                self.admission_bypasses += 1
                self.misses += 1
            else:
                gpu_misses.append(expert_id)

        self.hits += len(hits)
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

        def _run_gpu_group(
            experts_group: Sequence[int],
            *,
            slot_overrides: dict[int, int] | None = None,
        ) -> None:
            def _slot_for(eid: int) -> int:
                if slot_overrides is not None and eid in slot_overrides:
                    return slot_overrides[eid]
                return self._key_to_slot[layer_idx, eid]

            if rows.is_cuda and self._slot_dma_events:
                cur_stream = torch.cuda.current_stream(rows.device)
                for eid in experts_group:
                    slot = _slot_for(eid)
                    ev = self._slot_dma_events.pop(slot, None)
                    if ev is not None:
                        cur_stream.wait_event(ev)
            flat_indices: list[int] = []
            slot_ids: list[int] = []
            for eid in experts_group:
                slot = _slot_for(eid)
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
                        slot = _slot_for(eid)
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
                    slot = _slot_for(eid)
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
                    slot = _slot_for(eid)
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
                vals = expert_rows_fn(
                    rows[sub_idx // top_k],
                    self.gate_up,
                    self.down,
                    slot_t[start : start + chunk],
                )
                each.index_copy_(0, sub_idx, vals)

        def _stage_miss_chunk(
            chunk_ids: Sequence[int],
            *,
            protect: set[tuple[int, int]],
            on_dma: bool,
            ev_slot: int = 0,
        ) -> Any:
            for eid in chunk_ids:
                key = (layer_idx, eid)
                if key not in self._key_to_slot:
                    slot = self._select_victim_slot(protect=protect, update_slot_table=False)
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
                    self._key_to_slot[key] = slot
                    self._slot_to_key[slot] = key
                    self._touch(key)
                    self.misses += 1
            if on_dma and self._dma_stream is not None:
                ev = self._dma_events[ev_slot & 1]
                ev.record(self._dma_stream)
                return ev
            return None

        unpinned_cap = self._resident_capacity - len(self._pinned)
        use_async_dma = (
            self._dma_stream is not None
            and rows.is_cuda
            and bool(gpu_misses)
            and self._resident_capacity >= 4
            and unpinned_cap >= 2
            and gate_up_host.is_pinned()
            and down_host.is_pinned()
        )
        shared_out: torch.Tensor | None = None
        # Keep a single token's routes in one batch whenever they fit. Splitting
        # hits from misses changes a top-2 BMM into two GEMVs with different
        # FP16 rounding. Stage on the compute stream before reading any slot.
        route_protect = {(layer_idx, e) for e in positions}
        if (
            rows.is_cuda
            and num_rows == 1
            and not self.fp8
            and not cold_host
            and not scratch_misses
            and top_k <= 32
            and len(route_protect | self._pinned) <= self._resident_capacity
        ):
            _stage_miss_chunk(gpu_misses, protect=route_protect, on_dma=False)
            _run_gpu_group(list(positions))
            if shared_fn is not None:
                shared_out = shared_fn(rows)
        elif use_async_dma and self._dma_stream is not None:
            compute_stream = torch.cuda.current_stream(rows.device)
            dma_stream = self._dma_stream
            chunk_size = min(16, max(1, unpinned_cap // 2))
            miss_chunks = [list(c) for c in batched(gpu_misses, chunk_size, strict=False)]
            # Protect all resident hit slots if they fit alongside chunk 0 and pinned slots.
            hit_keys = {(layer_idx, e) for e in hits}
            miss0_keys = {(layer_idx, e) for e in miss_chunks[0]}
            hit_protect: set[tuple[int, int]] = (
                hit_keys
                if len(hit_keys | miss0_keys | self._pinned) <= self._resident_capacity
                else set()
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
            if shared_fn is not None:
                # Overlap resident shared-expert GPU compute with miss_chunks[0] H2D DMA!
                shared_out = shared_fn(rows)
            if (hits and not hits_ran) or shared_out is not None:
                prev_done.record(compute_stream)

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
            if shared_fn is not None:
                # Queue resident shared-expert GPU compute before host-CPU cold GEMVs overlap.
                shared_out = shared_fn(rows)

            for eid in cold_host:
                pos_list = positions[eid]
                idx_t = torch.tensor(pos_list, dtype=torch.long, device=rows.device)
                vals = self._compute_cold_on_host(
                    rows[idx_t // top_k], gate_up_host, down_host, eid, scales=scales
                )
                each.index_copy_(0, idx_t, vals)

            if gpu_misses:
                batch_cap = max(1, unpinned_cap)
                for group in batched(gpu_misses, batch_cap, strict=False):
                    protect = {(layer_idx, e) for e in group}
                    _stage_miss_chunk(group, protect=protect, on_dma=False)
                    _run_gpu_group(group)

        if scratch_misses:
            # Execute 1st-hit cold tail experts via transient scratch slots (0 resident evictions).
            scratch_map: dict[int, int] = {}
            for s_idx, eid in enumerate(scratch_misses):
                slot = self._scratch_slots[s_idx]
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
                scratch_map[eid] = slot
            _run_gpu_group(scratch_misses, slot_overrides=scratch_map)

        if use_async_dma and cold_host:
            for eid in cold_host:
                pos_list = positions[eid]
                idx_t = torch.tensor(pos_list, dtype=torch.long, device=rows.device)
                vals = self._compute_cold_on_host(
                    rows[idx_t // top_k], gate_up_host, down_host, eid, scales=scales
                )
                each.index_copy_(0, idx_t, vals)

        if shared_fn is not None and shared_out is None:
            shared_out = shared_fn(rows)

        ordered = each.float().view(num_rows, top_k, rows.shape[1])
        routed_out = (ordered * weights.unsqueeze(-1)).sum(dim=1).to(rows.dtype)
        return routed_out if shared_out is None else routed_out + shared_out
