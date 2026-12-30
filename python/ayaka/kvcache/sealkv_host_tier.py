"""Active Cold Host-RAM Slab Store for SealKV Tiered long-context sequences.

Unlike :class:`~ayaka.kvcache.host_store.HostKVStore` (an eviction LRU for idle prefix blocks),
:class:`ActiveColdSlabStore` holds the canonical K4/V2 cold groups of **currently running**
long-context requests in a head-major layout:

    host_k: [num_layers, num_kv_heads, max_slots, 8 * k_rec_bytes]  (uint8, CPU)
    host_v: [num_layers, num_kv_heads, max_slots, 8 * v_rec_bytes]  (uint8, CPU)

Because GQA query groups select different cold group subsets per KV head, keeping each
``(layer, kv_head, slot)`` as one contiguous ``8 * rec_bytes`` row lets CPU gathers into
double-buffered pinned staging slabs execute as sequential memory copies with zero stride
waste, then stream asynchronously into GPU ``Slab A / Slab B`` over a dedicated H2D stream.

Importing this module does not import torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ayaka.core.errors import EngineError
from ayaka.kvcache.sealkv import SealKVSpec, sealkv_record_bytes
from ayaka.kvcache.sealkv_tiered_memory import SEALKV_TIERED_GROUP_BLOCKS
from ayaka.utils.torch_utils import require_torch, resolve_device
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

__all__ = [
    "ActiveColdSlabStore",
    "ColdSlotUnavailableError",
    "HostTierStats",
]


class ColdSlotUnavailableError(EngineError):
    """Raised when a required cold host-RAM group cannot be read or staged reliably."""


@dataclass(frozen=True, slots=True)
class HostTierStats:
    """Memory footprint and transfer counters for :class:`ActiveColdSlabStore`."""

    max_slots: int
    max_stage_groups: int
    max_batch: int
    host_cold_bytes: int
    host_pinned_bytes: int
    gpu_staging_bytes: int
    d2h_bytes_total: int
    h2d_bytes_total: int
    d2h_ops: int
    h2d_ops: int
    pinned_staging: bool


class ActiveColdSlabStore:
    """Head-major host-RAM cold group store with double-buffered pinned & GPU staging slabs.

    Slot ``0`` is reserved as zero-padding; valid group slots are ``1 .. max_slots - 1``.
    Works identically on CPU (for deterministic unit tests) and CUDA (with dedicated D2H and
    H2D streams plus CUDA event synchronization).
    """

    def __init__(
        self,
        spec: SealKVSpec,
        *,
        max_slots: int,
        max_stage_groups: int,
        max_batch: int = 1,
        device: object = "cpu",
        pinned_staging: bool = True,
        allow_pageable_staging: bool = True,
    ) -> None:
        require_int(max_slots, "max_slots", minimum=2)
        require_int(max_stage_groups, "max_stage_groups", minimum=1)
        require_int(max_batch, "max_batch", minimum=1)
        torch = require_torch(capability="sealkv_tiered_host_tier")
        dev = resolve_device(device)

        self._torch = torch
        self._spec = spec
        self._device = dev
        self._is_cuda = dev.type == "cuda"
        self._max_slots = max_slots
        self._max_stage_groups = max_stage_groups
        self._max_batch = max_batch
        self._k_rec_bytes = sealkv_record_bytes(spec.head_dim, spec.k_bits)
        self._v_rec_bytes = sealkv_record_bytes(spec.head_dim, spec.v_bits)
        self._k_group_bytes = SEALKV_TIERED_GROUP_BLOCKS * self._k_rec_bytes
        self._v_group_bytes = SEALKV_TIERED_GROUP_BLOCKS * self._v_rec_bytes

        # Guard against 64-bit byte-offset overflow before allocating.
        k_host_bytes = spec.num_layers * spec.num_kv_heads * max_slots * self._k_group_bytes
        v_host_bytes = spec.num_layers * spec.num_kv_heads * max_slots * self._v_group_bytes
        if k_host_bytes + v_host_bytes > (1 << 62):
            raise ValueError("requested cold host slab store exceeds int64 addressing ceiling")

        # Main cold store lives in regular pageable CPU RAM so 12+ GB allocations never hit
        # OS RLIMIT_MEMLOCK / WDDM pinned ceilings; slot 0 is zeroed as sentinel.
        self._host_k: Tensor = torch.empty(
            (spec.num_layers, spec.num_kv_heads, max_slots, self._k_group_bytes),
            dtype=torch.uint8,
            device="cpu",
        )
        self._host_v: Tensor = torch.empty(
            (spec.num_layers, spec.num_kv_heads, max_slots, self._v_group_bytes),
            dtype=torch.uint8,
            device="cpu",
        )
        self._host_k[:, :, 0].zero_()
        self._host_v[:, :, 0].zero_()

        # Double-buffered staging slabs (Slab A = 0, Slab B = 1) for overlapped layer prefetch.
        stage_k_shape = (max_batch, spec.num_kv_heads, max_stage_groups, self._k_group_bytes)
        stage_v_shape = (max_batch, spec.num_kv_heads, max_stage_groups, self._v_group_bytes)
        use_pin = self._is_cuda and pinned_staging
        try:
            self._pin_k = tuple(
                torch.empty(stage_k_shape, dtype=torch.uint8, device="cpu", pin_memory=use_pin)
                for _ in range(2)
            )
            self._pin_v = tuple(
                torch.empty(stage_v_shape, dtype=torch.uint8, device="cpu", pin_memory=use_pin)
                for _ in range(2)
            )
            self._pinned_staging = use_pin
        except RuntimeError:
            if not allow_pageable_staging:
                raise
            self._pin_k = tuple(
                torch.empty(stage_k_shape, dtype=torch.uint8, device="cpu") for _ in range(2)
            )
            self._pin_v = tuple(
                torch.empty(stage_v_shape, dtype=torch.uint8, device="cpu") for _ in range(2)
            )
            self._pinned_staging = False

        self._gpu_slab_k = tuple(
            torch.empty(stage_k_shape, dtype=torch.uint8, device=dev) for _ in range(2)
        )
        self._gpu_slab_v = tuple(
            torch.empty(stage_v_shape, dtype=torch.uint8, device=dev) for _ in range(2)
        )

        self._d2h_stream: Any = torch.cuda.Stream(device=dev) if self._is_cuda else None
        self._h2d_stream: Any = torch.cuda.Stream(device=dev) if self._is_cuda else None
        self._slab_free_events: list[Any] = [None, None]

        # Fault-injection hook for deterministic resilience tests (never silently drops groups).
        self._fail_next_read = False
        self._d2h_bytes = 0
        self._h2d_bytes = 0
        self._d2h_ops = 0
        self._h2d_ops = 0

    @property
    def spec(self) -> SealKVSpec:
        return self._spec

    @property
    def k_group_bytes(self) -> int:
        return self._k_group_bytes

    @property
    def v_group_bytes(self) -> int:
        return self._v_group_bytes

    @property
    def max_slots(self) -> int:
        return self._max_slots

    @property
    def max_stage_groups(self) -> int:
        return self._max_stage_groups

    def inject_read_failure(self) -> None:
        """Arm one simulated H2D/host-read fault for resilience testing."""
        self._fail_next_read = True

    def _validate_layer(self, layer_idx: int) -> None:
        if layer_idx < 0 or layer_idx >= self._spec.num_layers:
            raise ValueError(f"layer_idx {layer_idx} out of range [0, {self._spec.num_layers})")

    def _validate_slot(self, slot: int) -> None:
        if slot <= 0 or slot >= self._max_slots:
            raise ValueError(f"cold host slot {slot} out of range [1, {self._max_slots - 1}]")

    def store_group(
        self,
        layer_idx: int,
        slot: int,
        sealed_k_blocks: Tensor,
        sealed_v_blocks: Tensor,
    ) -> Any:
        """Persist one sealed group (8 blocks) for ``layer_idx`` into host ``slot``.

        Args:
            sealed_k_blocks: ``[8, num_kv_heads, k_rec_bytes]`` uint8 on CPU or GPU.
            sealed_v_blocks: ``[8, num_kv_heads, v_rec_bytes]`` uint8 on CPU or GPU.

        Returns:
            A CUDA event signaling D2H completion (or ``None`` on CPU).
        """
        self._validate_layer(layer_idx)
        self._validate_slot(slot)
        h_kv = self._spec.num_kv_heads
        expected_k = (SEALKV_TIERED_GROUP_BLOCKS, h_kv, self._k_rec_bytes)
        expected_v = (SEALKV_TIERED_GROUP_BLOCKS, h_kv, self._v_rec_bytes)
        if tuple(sealed_k_blocks.shape) != expected_k or tuple(sealed_v_blocks.shape) != expected_v:
            raise ValueError(
                f"expected sealed group shapes K={expected_k}, V={expected_v}; "
                f"got K={tuple(sealed_k_blocks.shape)}, V={tuple(sealed_v_blocks.shape)}"
            )

        # Transpose [8, Hkv, rec_bytes] -> [Hkv, 8 * rec_bytes] contiguous per head
        k_hm = sealed_k_blocks.permute(1, 0, 2).reshape(h_kv, self._k_group_bytes).contiguous()
        v_hm = sealed_v_blocks.permute(1, 0, 2).reshape(h_kv, self._v_group_bytes).contiguous()

        event: Any = None
        if self._is_cuda and k_hm.is_cuda:
            d2h = self._d2h_stream
            d2h.wait_stream(self._torch.cuda.current_stream(self._device))
            with self._torch.cuda.stream(d2h):
                k_hm.record_stream(d2h)
                v_hm.record_stream(d2h)
                # Copy synchronously into pageable host buffer on the side D2H stream
                self._host_k[layer_idx, :, slot].copy_(k_hm, non_blocking=False)
                self._host_v[layer_idx, :, slot].copy_(v_hm, non_blocking=False)
                event = d2h.record_event()
        else:
            self._host_k[layer_idx, :, slot].copy_(k_hm.cpu())
            self._host_v[layer_idx, :, slot].copy_(v_hm.cpu())

        self._d2h_bytes += h_kv * (self._k_group_bytes + self._v_group_bytes)
        self._d2h_ops += 1
        return event

    def store_groups_all_layers(
        self,
        slots: Sequence[int],
        sealed_k_all: Tensor,
        sealed_v_all: Tensor,
        block_ids: Tensor,
    ) -> Any:
        """Persist ``G`` newly sealed groups across all layers in one batched D2H call.

        Args:
            slots: Length-``G`` sequence of destination host slots (``1 .. max_slots - 1``).
            sealed_k_all: ``[num_layers, num_sealed_blocks, num_kv_heads, k_rec_bytes]``.
            sealed_v_all: ``[num_layers, num_sealed_blocks, num_kv_heads, v_rec_bytes]``.
            block_ids: ``[G, 8]`` integer physical sealed block IDs.
        """
        num_groups = len(slots)
        if num_groups == 0:
            return None
        for slot in slots:
            self._validate_slot(slot)
        if tuple(block_ids.shape) != (num_groups, SEALKV_TIERED_GROUP_BLOCKS):
            raise ValueError(
                f"block_ids must have shape ({num_groups}, {SEALKV_TIERED_GROUP_BLOCKS}), "
                f"got {tuple(block_ids.shape)}"
            )

        h_kv = self._spec.num_kv_heads
        num_layers = self._spec.num_layers
        flat_ids = block_ids.reshape(-1).long()
        # Gather on source device: [L, G*8, Hkv, rec] -> [L, Hkv, G, 8*rec]
        k_gathered = (
            sealed_k_all.index_select(1, flat_ids)
            .reshape(num_layers, num_groups, SEALKV_TIERED_GROUP_BLOCKS, h_kv, self._k_rec_bytes)
            .permute(0, 3, 1, 2, 4)
            .reshape(num_layers, h_kv, num_groups, self._k_group_bytes)
            .contiguous()
        )
        v_gathered = (
            sealed_v_all.index_select(1, flat_ids)
            .reshape(num_layers, num_groups, SEALKV_TIERED_GROUP_BLOCKS, h_kv, self._v_rec_bytes)
            .permute(0, 3, 1, 2, 4)
            .reshape(num_layers, h_kv, num_groups, self._v_group_bytes)
            .contiguous()
        )
        slot_idx = self._torch.tensor(list(slots), dtype=self._torch.long, device="cpu")
        event: Any = None
        if self._is_cuda and k_gathered.is_cuda:
            d2h = self._d2h_stream
            d2h.wait_stream(self._torch.cuda.current_stream(self._device))
            with self._torch.cuda.stream(d2h):
                k_gathered.record_stream(d2h)
                v_gathered.record_stream(d2h)
                k_cpu = k_gathered.cpu()
                v_cpu = v_gathered.cpu()
                self._host_k[:, :, slot_idx] = k_cpu
                self._host_v[:, :, slot_idx] = v_cpu
                event = d2h.record_event()
        else:
            self._host_k[:, :, slot_idx] = k_gathered.cpu()
            self._host_v[:, :, slot_idx] = v_gathered.cpu()

        self._d2h_bytes += (
            num_layers * h_kv * num_groups * (self._k_group_bytes + self._v_group_bytes)
        )
        self._d2h_ops += 1
        return event

    def mark_slab_consumed(self, slab_idx: int) -> None:
        """Record an event on the compute stream so the next prefetch waits before reusing slab."""
        idx = slab_idx & 1
        if self._is_cuda:
            self._slab_free_events[idx] = self._torch.cuda.current_stream(
                self._device
            ).record_event()

    def stage_layer_slab(
        self,
        layer_idx: int,
        slab_idx: int,
        selected_slots: Tensor,
    ) -> tuple[Tensor, Tensor, Any]:
        """Gather per-KV-head ``selected_slots`` ``[batch, Hkv, G_sel]`` into GPU slab ``slab_idx``.

        Slot ``0`` entries map cleanly to the zeroed padding slot in host RAM.

        Returns:
            ``(gpu_slab_k_view, gpu_slab_v_view, ready_event)`` with shapes
            ``[batch, Hkv, G_sel, 8 * rec_bytes]``.

        Raises:
            ColdSlotUnavailableError: On injected/runtime read faults or out-of-range slot IDs.
        """
        if self._fail_next_read:
            self._fail_next_read = False
            raise ColdSlotUnavailableError(
                f"cold host slab read failed for layer {layer_idx} (slab {slab_idx})"
            )
        self._validate_layer(layer_idx)
        idx = slab_idx & 1
        if selected_slots.ndim != 3:
            raise ValueError(
                f"selected_slots must be 3D [batch, Hkv, G_sel], got {tuple(selected_slots.shape)}"
            )
        batch, h_kv, g_sel = (
            int(selected_slots.shape[0]),
            int(selected_slots.shape[1]),
            int(selected_slots.shape[2]),
        )
        if (
            batch > self._max_batch
            or h_kv != self._spec.num_kv_heads
            or g_sel > self._max_stage_groups
        ):
            raise ValueError(
                f"selected_slots shape {(batch, h_kv, g_sel)} exceeds staging capacity "
                f"({self._max_batch}, {self._spec.num_kv_heads}, {self._max_stage_groups})"
            )

        slots_cpu = selected_slots.detach().to(device="cpu", dtype=self._torch.long)
        if g_sel > 0:
            lo = int(slots_cpu.min().item())
            hi = int(slots_cpu.max().item())
            if lo < 0 or hi >= self._max_slots:
                raise ColdSlotUnavailableError(
                    f"cold slot index out of range [{lo}, {hi}] for max_slots={self._max_slots}"
                )

        pin_k = self._pin_k[idx][:batch, :, :g_sel]
        pin_v = self._pin_v[idx][:batch, :, :g_sel]
        gpu_k = self._gpu_slab_k[idx][:batch, :, :g_sel]
        gpu_v = self._gpu_slab_v[idx][:batch, :, :g_sel]

        if g_sel == 0:
            return gpu_k, gpu_v, None

        # Wait for prior compute on this slab before overwriting pinned/GPU buffers.
        free_ev = self._slab_free_events[idx]
        if self._is_cuda and free_ev is not None:
            free_ev.synchronize()

        hk_layer = self._host_k[layer_idx]  # [Hkv, max_slots, k_group_bytes]
        hv_layer = self._host_v[layer_idx]  # [Hkv, max_slots, v_group_bytes]
        for b in range(batch):
            for h in range(h_kv):
                sel_h = slots_cpu[b, h]
                self._torch.index_select(hk_layer[h], 0, sel_h, out=pin_k[b, h])
                self._torch.index_select(hv_layer[h], 0, sel_h, out=pin_v[b, h])

        ready_event: Any = None
        if self._is_cuda:
            h2d = self._h2d_stream
            with self._torch.cuda.stream(h2d):
                gpu_k.copy_(pin_k, non_blocking=self._pinned_staging)
                gpu_v.copy_(pin_v, non_blocking=self._pinned_staging)
                ready_event = h2d.record_event()
        else:
            gpu_k.copy_(pin_k)
            gpu_v.copy_(pin_v)

        self._h2d_bytes += batch * h_kv * g_sel * (self._k_group_bytes + self._v_group_bytes)
        self._h2d_ops += 1
        return gpu_k, gpu_v, ready_event

    def wait_slab(self, ready_event: Any) -> None:
        """Order the current compute stream after ``ready_event`` without blocking the CPU."""
        if self._is_cuda and ready_event is not None:
            self._torch.cuda.current_stream(self._device).wait_event(ready_event)

    def flush(self) -> None:
        """Drain pending D2H and H2D streams."""
        if self._is_cuda:
            if self._d2h_stream is not None:
                self._d2h_stream.synchronize()
            if self._h2d_stream is not None:
                self._h2d_stream.synchronize()

    def stats(self) -> HostTierStats:
        return HostTierStats(
            max_slots=self._max_slots,
            max_stage_groups=self._max_stage_groups,
            max_batch=self._max_batch,
            host_cold_bytes=int(self._host_k.nbytes + self._host_v.nbytes),
            host_pinned_bytes=sum(int(x.nbytes) for x in (*self._pin_k, *self._pin_v)),
            gpu_staging_bytes=sum(int(x.nbytes) for x in (*self._gpu_slab_k, *self._gpu_slab_v)),
            d2h_bytes_total=self._d2h_bytes,
            h2d_bytes_total=self._h2d_bytes,
            d2h_ops=self._d2h_ops,
            h2d_ops=self._h2d_ops,
            pinned_staging=self._pinned_staging,
        )
