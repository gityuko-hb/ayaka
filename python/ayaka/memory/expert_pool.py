"""One bounded LRU of immutable host experts shared by equal-shaped MoE layers."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import functional

from ayaka.memory.cpu_simd import cpu_bf16_gemv, has_native_cpu_simd
from ayaka.memory.pure_cache import PureCache, PureCacheKind, PureCacheStepResult
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

__all__ = ["ExpertPool", "PagedExpertPool", "PagedExpertStats"]


class ExpertPool:
    """Eager decode cache for stacked SiLU experts, owned by one runner and stream.

    Each layer supplies its own stable key and CPU views of its immutable parameters.
    A consumer must finish enqueueing reads of a yielded batch before requesting the next.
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
    ) -> None:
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
        self.hits = self.misses = 0

    def _upload(self, key: tuple[object, int], gate_up: torch.Tensor, down: torch.Tensor) -> int:
        if len(self._lru) == self.capacity:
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
            for expert in misses:
                self._upload((layer, expert), gate_up, down)
            yield routes(list(positions))
            return

        if hits:
            yield routes(hits)
        for group in batched(misses, self.capacity, strict=False):
            for expert in group:
                self._upload((layer, expert), gate_up, down)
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
        use_pure_cache: bool = True,
    ) -> None:
        self.capacity = require_int(slots, "slots", minimum=1)
        self.num_layers = require_int(num_layers, "num_layers", minimum=1)
        self.num_experts = require_int(num_experts, "num_experts", minimum=1)
        self.hidden_size = require_int(hidden_size, "hidden_size", minimum=1)
        self.intermediate_size = require_int(intermediate_size, "intermediate_size", minimum=1)
        self.host_compute_max_rows = require_int(
            host_compute_max_rows, "host_compute_max_rows", minimum=0
        )
        if not 0.0 < ema_decay <= 1.0:
            raise ValueError(f"ema_decay must be in (0, 1], got {ema_decay}")
        self._ema_decay = float(ema_decay)

        dev = torch.device(device)
        self._device = dev
        # Slot 0 is the zero-filled padding/miss sentinel; usable slots are 1..capacity.
        self.gate_up = torch.zeros(
            self.capacity + 1, 2 * self.intermediate_size, self.hidden_size, dtype=dtype, device=dev
        )
        self.down = torch.zeros(
            self.capacity + 1, self.hidden_size, self.intermediate_size, dtype=dtype, device=dev
        )
        self.slot_table = torch.zeros(
            (self.num_layers, self.num_experts), dtype=torch.int32, device=dev
        )
        self.bytes_per_slot = (self.gate_up.nbytes + self.down.nbytes) // (self.capacity + 1)

        # Host-side bookkeeping synchronized with device slot_table.
        self._key_to_slot: dict[tuple[int, int], int] = {}
        self._slot_to_key: dict[int, tuple[int, int]] = {}
        self._free_slots: list[int] = list(range(self.capacity, 0, -1))
        self._pinned: set[tuple[int, int]] = set()
        self._ema_scores: dict[tuple[int, int], float] = {}
        self._step_clock = 0
        self._last_touch: dict[tuple[int, int], int] = {}

        # Dedicated async DMA stream + per-layer completion events on CUDA.
        self._dma_stream: Any = torch.cuda.Stream(device=dev) if dev.type == "cuda" else None
        self._layer_events: dict[int, Any] = {}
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

    @property
    def device(self) -> torch.device:
        return self._device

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
        self._free_slots = list(range(self.capacity, 0, -1))
        self._pinned.clear()
        self._ema_scores.clear()
        self._last_touch.clear()
        self._layer_events.clear()
        self.slot_table.zero_()
        self.gate_up[0].zero_()
        self.down[0].zero_()
        if self._pure_cache is not None:
            self._pure_cache.reset()
        self.hits = self.misses = self.prefetches = self.evictions = self.host_compute_calls = 0

    def _validate_layer(self, layer_idx: int) -> None:
        if not 0 <= layer_idx < self.num_layers:
            raise ValueError(f"layer_idx {layer_idx} out of range [0, {self.num_layers})")

    def _touch(self, key: tuple[int, int]) -> None:
        self._step_clock += 1
        prev = self._ema_scores.get(key, 0.0)
        self._ema_scores[key] = prev * self._ema_decay + 1.0
        self._last_touch[key] = self._step_clock

    def _select_victim_slot(self, protect: set[tuple[int, int]] | None = None) -> int:
        if self._free_slots:
            return self._free_slots.pop()
        victim_key: tuple[int, int] | None = None
        victim_rank: tuple[float, int] | None = None
        for key in self._key_to_slot:
            if key in self._pinned or (protect is not None and key in protect):
                continue
            rank = (self._ema_scores.get(key, 0.0), self._last_touch.get(key, 0))
            if victim_rank is None or rank < victim_rank:
                victim_rank = rank
                victim_key = key
        if victim_key is None:
            raise RuntimeError("all slots in PagedExpertPool are pinned or protected")
        slot = self._key_to_slot.pop(victim_key)
        self._slot_to_key.pop(slot, None)
        self.slot_table[victim_key[0], victim_key[1]] = 0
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
    ) -> None:
        if on_dma_stream and self._dma_stream is not None:
            with torch.cuda.stream(self._dma_stream):
                self.gate_up[slot].copy_(gate_up_host[expert_id], non_blocking=True)
                self.down[slot].copy_(down_host[expert_id], non_blocking=True)
                self.slot_table[layer_idx, expert_id] = slot
        else:
            self.gate_up[slot].copy_(gate_up_host[expert_id], non_blocking=True)
            self.down[slot].copy_(down_host[expert_id], non_blocking=True)
            self.slot_table[layer_idx, expert_id] = slot

    def stage_experts(
        self,
        layer_idx: int,
        expert_ids: Sequence[int],
        gate_up_host: torch.Tensor,
        down_host: torch.Tensor,
        *,
        pin: bool = False,
        async_dma: bool = False,
    ) -> int:
        """Load missing experts for ``layer_idx`` into VRAM slots and update ``slot_table``.

        When ``async_dma=True`` on CUDA, copies run on the dedicated DMA stream and record a
        completion event waited on by :meth:`wait_layer`, overlapping Layer ``L+1`` PCIe H2D
        with Layer ``L`` GPU compute.
        """
        self._validate_layer(layer_idx)
        if gate_up_host.ndim != 3 or down_host.ndim != 3:
            raise ValueError(
                "gate_up_host and down_host must be 3D stacked tensors [E, 2I, H] and [E, H, I]"
            )
        unique_ids = list(dict.fromkeys(int(e) for e in expert_ids))
        protect = {(layer_idx, e) for e in unique_ids}
        uploaded = 0
        for expert_id in unique_ids:
            if not 0 <= expert_id < self.num_experts:
                raise ValueError(f"expert_id {expert_id} out of range [0, {self.num_experts})")
            key = (layer_idx, expert_id)
            if key in self._key_to_slot:
                self._touch(key)
                if pin:
                    self._pinned.add(key)
                continue
            slot = self._select_victim_slot(protect=protect)
            self._copy_into_slot(
                slot,
                layer_idx,
                expert_id,
                gate_up_host,
                down_host,
                on_dma_stream=async_dma,
            )
            self._key_to_slot[key] = slot
            self._slot_to_key[slot] = key
            self._touch(key)
            if pin:
                self._pinned.add(key)
            uploaded += 1
        if uploaded > 0 and async_dma and self._dma_stream is not None:
            ev = torch.cuda.Event()
            ev.record(self._dma_stream)
            self._layer_events[layer_idx] = ev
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
    ) -> int:
        """Asynchronously prefetch predicted/hot experts for ``layer_idx`` on the DMA stream."""
        return self.stage_experts(
            layer_idx,
            expert_ids,
            gate_up_host,
            down_host,
            pin=False,
            async_dma=True,
        )

    def wait_layer(self, layer_idx: int) -> None:
        """Synchronize the current compute stream with any pending async DMA for ``layer_idx``."""
        ev = self._layer_events.pop(layer_idx, None)
        if ev is not None and self._device.type == "cuda":
            torch.cuda.current_stream(self._device).wait_event(ev)

    def unpin_layer(self, layer_idx: int) -> None:
        """Unpin all pinned experts belonging to ``layer_idx``."""
        self._pinned = {k for k in self._pinned if k[0] != layer_idx}

    def slot_of(self, layer_idx: int, expert_id: int) -> int:
        """Return host-known VRAM slot id (`1..capacity`) or `0` if absent."""
        return self._key_to_slot.get((layer_idx, expert_id), 0)

    def lookup_slots_in_graph(self, layer_idx: int, ids: torch.Tensor) -> torch.Tensor:
        """Pure-device CUDA-Graph-safe indirection ``ids -> slot_table[layer_idx, ids]``."""
        return self.slot_table[layer_idx].index_select(0, ids.reshape(-1).long()).view_as(ids)

    def _compute_cold_on_host(
        self,
        rows_gpu: torch.Tensor,
        gate_up_host: torch.Tensor,
        down_host: torch.Tensor,
        expert_id: int,
    ) -> torch.Tensor:
        """Evaluate a cold expert directly on host pinned RAM (saves 20+ MB PCIe transfer)."""
        x_cpu = rows_gpu.detach().to("cpu", non_blocking=False)
        w_gu = gate_up_host[expert_id]
        w_dn = down_host[expert_id]
        inner = self.intermediate_size
        if (
            w_gu.dtype == torch.bfloat16
            and w_dn.dtype == torch.bfloat16
            and has_native_cpu_simd()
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
    ) -> torch.Tensor:
        """Exact MoE dispatch combining VRAM slot hits, LFU-evicted GPU misses, and optional
        Roofline host-CPU execution for cold low-batch experts.
        """
        self._validate_layer(layer_idx)
        self.wait_layer(layer_idx)
        num_rows, top_k = ids.shape
        each = rows.new_empty((ids.numel(), rows.shape[1]))

        positions: dict[int, list[int]] = {}
        routed: list[int] = ids.flatten().cpu().numpy().tolist()
        for flat_idx, expert_id in enumerate(routed):
            if not 0 <= expert_id < self.num_experts:
                raise ValueError(f"expert ID {expert_id} outside [0, {self.num_experts})")
            positions.setdefault(expert_id, []).append(flat_idx)

        hits: list[int] = []
        cold_host: list[int] = []
        gpu_misses: list[int] = []
        for expert_id, pos_list in positions.items():
            key = (layer_idx, expert_id)
            if key in self._key_to_slot:
                self._touch(key)
                hits.append(expert_id)
            elif self.host_compute_max_rows > 0 and len(pos_list) <= self.host_compute_max_rows:
                cold_host.append(expert_id)
                self.misses += 1
            else:
                gpu_misses.append(expert_id)

        self.hits += len(hits)

        def _run_gpu_group(experts_group: Sequence[int]) -> None:
            flat_indices: list[int] = []
            slot_ids: list[int] = []
            for eid in experts_group:
                slot = self._key_to_slot[layer_idx, eid]
                p_list = positions[eid]
                flat_indices.extend(p_list)
                slot_ids.extend([slot] * len(p_list))
            idx_t = torch.tensor(flat_indices, dtype=torch.long, device=rows.device)
            slot_t = torch.tensor(slot_ids, dtype=torch.int32, device=rows.device)
            chunk = min(self.capacity, 32)
            for start in range(0, slot_t.numel(), chunk):
                sub_idx = idx_t[start : start + chunk]
                vals = expert_rows_fn(
                    rows[sub_idx // top_k],
                    self.gate_up,
                    self.down,
                    slot_t[start : start + chunk],
                )
                each.index_copy_(0, sub_idx, vals)

        if hits:
            _run_gpu_group(hits)

        for eid in cold_host:
            pos_list = positions[eid]
            idx_t = torch.tensor(pos_list, dtype=torch.long, device=rows.device)
            vals = self._compute_cold_on_host(rows[idx_t // top_k], gate_up_host, down_host, eid)
            each.index_copy_(0, idx_t, vals)

        if gpu_misses:
            for group in batched(gpu_misses, self.capacity, strict=False):
                protect = {(layer_idx, e) for e in group}
                for eid in group:
                    key = (layer_idx, eid)
                    if key not in self._key_to_slot:
                        slot = self._select_victim_slot(protect=protect)
                        self._copy_into_slot(
                            slot, layer_idx, eid, gate_up_host, down_host, on_dma_stream=False
                        )
                        self._key_to_slot[key] = slot
                        self._slot_to_key[slot] = key
                        self._touch(key)
                        self.misses += 1
                _run_gpu_group(group)

        ordered = each.float().view(num_rows, top_k, rows.shape[1])
        return (ordered * weights.unsqueeze(-1)).sum(dim=1).to(rows.dtype)
