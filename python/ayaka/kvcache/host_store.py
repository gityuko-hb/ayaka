"""Host-RAM second-tier KV cache with asynchronous write-behind and race-free promotion."""

from __future__ import annotations

import importlib
import threading
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any, Final

from ayaka.kvcache.codecs import HostCodec, RawHostCodec, resolve_host_codec
from ayaka.utils.torch_utils import require_torch
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from torch import Tensor

    from ayaka.kvcache.storage.pool import KVPool, LatentKVPool
    from ayaka.kvcache.storage.spec import KVGroup, LatentKVGroup

__all__ = ["HostKVStats", "HostKVStore", "LayerPromoteHandle"]


#: Device scratch one restore may take at a time.
_RESTORE_SCRATCH_BYTES: Final = 64 * 1024**2


@cache
def _cuda_runtime() -> Any:
    # Available with the CUDA torch extra. Keep the tensor copy fallback for
    # alternate installations and machines without the runtime bindings.
    try:
        return importlib.import_module("cuda.bindings.runtime")
    except (ImportError, OSError):
        return None


def _copy_layers(runtime: Any, stream: int, src: Tensor, dst: Tensor) -> None:
    """Copy one raw block across layers without staging a contiguous CPU tensor."""
    if (
        src.dtype != dst.dtype
        or src.shape != dst.shape
        or not src[0].is_contiguous()
        or not dst[0].is_contiguous()
    ):
        raise ValueError("expected matching, contiguous layer slices for raw KV transfer")
    size = src.element_size()
    (status,) = runtime.cudaMemcpy2DAsync(
        dst.data_ptr(),
        dst.stride(0) * size,
        src.data_ptr(),
        src.stride(0) * size,
        src[0].numel() * size,
        src.size(0),
        runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost,
        stream,
    )
    if status != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaMemcpy2DAsync failed with {status}")


@dataclass(frozen=True, slots=True)
class HostKVStats:
    """Snapshot of the host-RAM KV block store."""

    capacity_blocks: int
    stored_blocks: int
    offloads: int
    promotions: int
    host_evictions: int
    inflight_offloads: int
    pinned_memory: bool


@dataclass(slots=True)
class _InFlightOffload:
    slot: int
    future: Future[None] | None = None
    event: Any = None


class LayerPromoteHandle:
    """Fence a batch before reading or reusing its destination blocks.

    On CUDA each wait inserts a device dependency on the current stream of the
    corresponding pool. On CPU the data is already available.
    """

    def __init__(self, events: dict[int, tuple[Any, Any]]) -> None:
        self._events = events

    def wait_layer(self, layer_id: int) -> None:
        """Wait for all promoted blocks of this model layer."""
        device, event = self._events[layer_id]
        if event is not None:
            torch = require_torch(capability="host_kv_store")
            torch.cuda.current_stream(device).wait_event(event)

    def wait_all(self) -> None:
        """Order subsequent work after the entire batch."""
        for layer in self._events:
            self.wait_layer(layer)


class HostKVStore:
    """Fixed-capacity LRU host-RAM tier for evicted KV cache blocks.

    Args:
        groups: KV cache groups matching the device pools.
        capacity_blocks: Maximum logical KV blocks cached in host RAM (identical across groups).
        pinned: Whether to request page-locked (pinned) host memory.
        allow_pageable: Allow falling back to pageable host memory if pinning fails.
        layer_major: Allocate adjacent host slots per layer for batched promotion.
            Opt in only for contiguous prefixes. Single-block offload becomes strided.
        max_inflight_offloads: Maximum concurrent background offload tasks before blocking.
    """

    def __init__(
        self,
        groups: Sequence[KVGroup | LatentKVGroup],
        capacity_blocks: int,
        *,
        pinned: bool = True,
        allow_pageable: bool = False,
        max_inflight_offloads: int = 8,
        codec: HostCodec | str | None = None,
        layer_major: bool = False,
    ) -> None:
        if not groups:
            raise ValueError("HostKVStore requires at least one KV group")
        cap = require_int(capacity_blocks, "capacity_blocks", minimum=1)
        inflight_cap = require_int(max_inflight_offloads, "max_inflight_offloads", minimum=1)
        torch = require_torch(capability="host_kv_store")
        resolved_codec = resolve_host_codec(codec)

        self._torch = torch
        self._groups: tuple[KVGroup | LatentKVGroup, ...] = tuple(groups)
        self._codec: HostCodec = resolved_codec
        self._capacity = cap
        self._max_inflight = inflight_cap
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ayaka-host-kv")
        self._streams: dict[int, Any] = {}
        self._promote_streams: dict[int, Any] = {}
        # Latest read per (group, slot, stream). Reuse must wait even if a different
        # thread initiated the promotion, or the destination pool has since changed.
        self._reads: dict[tuple[int, int], dict[Any, Any]] = {}

        k_hosts: list[Tensor] = []
        v_hosts: list[Tensor] = []
        all_pinned = True
        for group in self._groups:
            spec = group.spec
            if not resolved_codec.supports(spec):
                raise ValueError(
                    f"host codec {resolved_codec.name!r} does not support {type(spec).__name__}"
                )
            # Slot-major: one block's keys (or values / latents) across every layer are one
            # contiguous region, so offloading or promoting it is one DMA.
            k_buf, v_buf, pair_pinned = resolved_codec.alloc_host_pair(
                spec, cap, pinned=pinned, allow_pageable=allow_pageable
            )
            if layer_major:
                layers = spec.num_layers
                k_buf = k_buf.view(layers, cap, *k_buf.shape[2:]).transpose(0, 1)
                v_buf = v_buf.view(layers, cap, *v_buf.shape[2:]).transpose(0, 1)
            k_hosts.append(k_buf)
            v_hosts.append(v_buf)
            all_pinned = all_pinned and pair_pinned

        self._k_hosts = tuple(k_hosts)
        self._v_hosts = tuple(v_hosts)
        self._pinned = all_pinned
        self._pitched = layer_major and all_pinned and type(resolved_codec) is RawHostCodec
        self._free_slots: tuple[deque[int], ...] = tuple(deque(range(cap)) for _ in self._groups)
        self._slots: tuple[OrderedDict[bytes, int], ...] = tuple(
            OrderedDict() for _ in self._groups
        )
        self._inflight: tuple[dict[bytes, _InFlightOffload], ...] = tuple({} for _ in self._groups)
        self._protected: dict[bytes, int] = {}
        self._offloads = 0
        self._promotions = 0
        self._host_evictions = 0
        self._closed = False

    @property
    def capacity_blocks(self) -> int:
        """Maximum blocks held in host RAM per group."""
        return self._capacity

    @property
    def pinned_memory(self) -> bool:
        """Whether all host KV backing tensors are page-locked."""
        return self._pinned

    @property
    def codec(self) -> HostCodec:
        """Host codec used to encode and decode stored blocks."""
        return self._codec

    @property
    def codec_name(self) -> str:
        """Identifier of the configured host codec."""
        return self._codec.name

    def _cuda_stream(self, device: Any) -> Any:
        index = device.index or 0
        stream = self._streams.get(index)
        if stream is None:
            stream = self._torch.cuda.Stream(device=device)
            self._streams[index] = stream
        return stream

    def _reap_completed_locked(self, group_idx: int) -> None:
        done = [
            digest
            for digest, entry in self._inflight[group_idx].items()
            if (entry.future is not None and entry.future.done())
            or (entry.event is not None and entry.event.query())
        ]
        for digest in done:
            entry = self._inflight[group_idx].pop(digest)
            if entry.future is not None:
                entry.future.result()
            self._slots[group_idx][digest] = entry.slot
            self._slots[group_idx].move_to_end(digest)

    @contextmanager
    def protect(self, digests: Sequence[bytes]) -> Generator[None]:
        """Prevent LRU eviction of ``digests`` during concurrent offload callbacks."""
        unique = tuple(dict.fromkeys(digests))
        if not unique:
            yield
            return
        with self._lock:
            for digest in unique:
                self._protected[digest] = self._protected.get(digest, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                for digest in unique:
                    count = self._protected.get(digest, 0)
                    if count <= 1:
                        self._protected.pop(digest, None)
                    else:
                        self._protected[digest] = count - 1

    def _acquire_slot_locked(self, group_idx: int) -> int | None:
        self._reap_completed_locked(group_idx)
        free = self._free_slots[group_idx]
        if free:
            return free.popleft()
        slots = self._slots[group_idx]
        for digest in slots:
            if digest not in self._protected:
                evicted_slot = slots.pop(digest)
                self._host_evictions += 1
                return evicted_slot
        # Every unprotected slot is currently inflight: wait on the oldest unprotected entry.
        for oldest_digest, oldest in self._inflight[group_idx].items():
            if oldest_digest not in self._protected:
                self._inflight[group_idx].pop(oldest_digest)
                self._wait_entry(oldest)
                self._host_evictions += 1
                return oldest.slot
        return None

    @staticmethod
    def _wait_entry(entry: _InFlightOffload) -> None:
        if entry.future is not None:
            entry.future.result()
        if entry.event is not None:
            entry.event.synchronize()

    def offload(
        self, group_idx: int, block_id: int, digest: bytes, pool: KVPool | LatentKVPool
    ) -> bool:
        """Schedule asynchronous write-behind of an evicted block to host RAM."""
        k_src, v_src = pool.block_tensors(block_id)
        is_cuda = pool.device.type == "cuda"
        with self._lock:
            if self._closed:
                return False
            self._reap_completed_locked(group_idx)
            if digest in self._slots[group_idx]:
                self._slots[group_idx].move_to_end(digest)
                return False
            if digest in self._inflight[group_idx]:
                return False
            if sum(map(len, self._inflight)) >= self._max_inflight:
                g = next(i for i, writes in enumerate(self._inflight) if writes)
                self._wait_entry(next(iter(self._inflight[g].values())))
                self._reap_completed_locked(g)
            slot = self._acquire_slot_locked(group_idx)
            if slot is None:
                return False
            reads = self._reads.pop((group_idx, slot), {})
            if is_cuda:
                stream = self._cuda_stream(pool.device)
                for read in reads.values():
                    stream.wait_event(read)
                k_src.record_stream(stream)
                v_src.record_stream(stream)
                stream.wait_stream(self._torch.cuda.current_stream(pool.device))
                k_dst, v_dst = self._k_hosts[group_idx][slot], self._v_hosts[group_idx][slot]
                try:
                    with self._torch.cuda.stream(stream):
                        runtime = _cuda_runtime() if self._pitched else None
                        if runtime is not None:
                            _copy_layers(runtime, stream.cuda_stream, k_src, k_dst)
                            _copy_layers(runtime, stream.cuda_stream, v_src, v_dst)
                        elif k_dst.is_contiguous() and v_dst.is_contiguous():
                            self._codec.encode_into(k_src, v_src, k_dst, v_dst)
                        else:
                            # Keep even the fallback DMA on contiguous host slices.
                            for layer in range(k_dst.size(0)):
                                self._codec.encode_into(
                                    k_src[layer], v_src[layer], k_dst[layer], v_dst[layer]
                                )
                except Exception:
                    # A submitted key copy may still own both buffers if the
                    # value copy fails. Drain it before making the slot reusable.
                    stream.synchronize()
                    self._free_slots[group_idx].appendleft(slot)
                    raise
                event = stream.record_event()
                # The block goes back to the free list now and its next owner writes it on the
                # main stream (a prefill, or a promotion into it right away): that write must
                # wait for this copy to have read the block. A wait on the device; the host
                # does not block.
                self._torch.cuda.current_stream(pool.device).wait_event(event)
                self._inflight[group_idx][digest] = _InFlightOffload(slot=slot, event=event)
            else:
                for read in reads.values():
                    read.synchronize()
                k_snap = k_src.detach().clone()
                v_snap = v_src.detach().clone()

                def _write(
                    g: int = group_idx,
                    target_slot: int = slot,
                    k_copy: Tensor = k_snap,
                    v_copy: Tensor = v_snap,
                ) -> None:
                    self._codec.encode_into(
                        k_copy, v_copy, self._k_hosts[g][target_slot], self._v_hosts[g][target_slot]
                    )

                future = self._executor.submit(_write)
                self._inflight[group_idx][digest] = _InFlightOffload(slot=slot, future=future)
            self._offloads += 1
        return True

    def has(self, digest: bytes) -> bool:
        """Whether ``digest`` is stored or currently completing offload across every group."""
        with self._lock:
            if self._closed:
                return False
            for g in range(len(self._groups)):
                self._reap_completed_locked(g)
                if digest not in self._slots[g] and digest not in self._inflight[g]:
                    return False
            return True

    def promote(
        self,
        digest: bytes,
        dst_block_ids: Sequence[int],
        pools: Sequence[KVPool | LatentKVPool],
    ) -> bool:
        """Promote one block on the caller's current stream."""
        return self._promote((digest,), (dst_block_ids,), pools, pipeline=False) is not None

    def promote_batch_pipelined(
        self,
        digests: Sequence[bytes],
        dst_block_ids: Sequence[Sequence[int]],
        pools: Sequence[KVPool | LatentKVPool],
    ) -> LayerPromoteHandle | None:
        """Restore a prefix in layer order on a separate H2D stream.

        Supply one row of block IDs per digest, one column per group. A cache
        miss leaves every destination untouched. Call on the stream that owns
        the destination blocks and wait on the handle before consuming them.
        """
        return self._promote(digests, dst_block_ids, pools, pipeline=True)

    def _promote(
        self,
        digests: Sequence[bytes],
        destinations: Sequence[Sequence[int]],
        pools: Sequence[KVPool | LatentKVPool],
        *,
        pipeline: bool,
    ) -> LayerPromoteHandle | None:
        if len(destinations) != len(digests) or not digests:
            raise ValueError("expected one destination row per digest and a nonempty batch")
        size = len(self._groups)
        if len(pools) != size or any(len(row) != size for row in destinations):
            raise ValueError("dst_block_ids and pools must match number of groups")
        layers = [lid for group in self._groups for lid in group.layer_ids]
        if pipeline and len(set(layers)) != len(layers):
            raise ValueError("layer IDs must be unique across groups")
        for g, pool in enumerate(pools):
            ids = {row[g] for row in destinations}
            if pool.group != self._groups[g] or len(ids) != len(destinations):
                raise ValueError("expected matching pools and distinct destinations")
            if min(ids) < 1 or max(ids) >= pool.num_blocks:
                raise ValueError("invalid destination block")

        events: dict[int, tuple[Any, Any]] = {}
        with self._lock:
            if self._closed:
                return None
            # Keep slot ownership until all read fences have been published.
            for g in range(size):
                self._reap_completed_locked(g)
                if any(d not in self._slots[g] and d not in self._inflight[g] for d in digests):
                    return None
            for g, pool in enumerate(pools):
                stream = None
                if pool.device.type == "cuda":
                    current = self._torch.cuda.current_stream(pool.device)
                    stream = current
                    if pipeline:
                        index = pool.device.index or 0
                        if index not in self._promote_streams:
                            self._promote_streams[index] = self._torch.cuda.Stream(
                                device=pool.device
                            )
                        stream = self._promote_streams[index]
                        stream.wait_stream(current)

                slots: list[int] = []
                for digest in digests:
                    entry = self._inflight[g].get(digest)
                    if entry is None:
                        slots.append(self._slots[g][digest])
                        self._slots[g].move_to_end(digest)
                    else:
                        if stream is not None and entry.event is not None:
                            stream.wait_event(entry.event)
                        else:
                            self._wait_entry(entry)
                        slots.append(entry.slot)

                with self._torch.cuda.stream(stream) if stream is not None else nullcontext():
                    try:
                        self._copy_group(
                            g,
                            pool,
                            slots,
                            [row[g] for row in destinations],
                            stream,
                            events,
                            pipeline,
                        )
                    finally:
                        if stream is not None:
                            done = stream.record_event()
                            for slot in slots:
                                reads = self._reads.setdefault((g, slot), {})
                                for prior in list(reads):
                                    if reads[prior].query():
                                        del reads[prior]
                                reads[stream] = done
            self._promotions += len(digests)
        return LayerPromoteHandle(events)

    def _copy_group(
        self,
        g: int,
        pool: KVPool | LatentKVPool,
        slots: list[int],
        ids: list[int],
        stream: Any,
        events: dict[int, tuple[Any, Any]],
        pipeline: bool,
    ) -> None:
        k, v = self._k_hosts[g], self._v_hosts[g]
        # Torch can pack strided CPU views synchronously, before a queued CUDA
        # wait sees the offload finish. Keep each host read contiguous on CUDA.
        if not pipeline and (
            stream is None or (k[slots[0]].is_contiguous() and v[slots[0]].is_contiguous())
        ):
            self._codec.decode_into(k[slots[0]], v[slots[0]], *pool.block_tensors(ids[0]))
            return

        if stream is not None and self._pinned and type(self._codec) is RawHostCodec:
            self._copy_raw_staged(g, pool, slots, ids, stream)
            if pipeline:
                done = stream.record_event()
                events.update((lid, (pool.device, done)) for lid in self._groups[g].layer_ids)
            return

        # A layer-major buffer can transfer adjacent slots in one DMA.
        merge_slots = stream is None or (k[:, 0].is_contiguous() and v[:, 0].is_contiguous())
        runs: list[tuple[int, int, int]] = []
        for slot, block in zip(slots, ids, strict=True):
            if merge_slots and runs:
                src, dst, count = runs[-1]
                if (slot, block) == (src + count, dst + count):
                    runs[-1] = (src, dst, count + 1)
                    continue
            runs.append((slot, block, 1))
        for layer, lid in enumerate(self._groups[g].layer_ids):
            dst_k, dst_v = pool.layer_tensors(lid)
            if stream is not None:
                dst_k.record_stream(stream)
                dst_v.record_stream(stream)
            for src, dst, count in runs:
                self._codec.decode_into(
                    k[src : src + count, layer],
                    v[src : src + count, layer],
                    dst_k[dst : dst + count],
                    dst_v[dst : dst + count],
                )
            if pipeline:
                events[lid] = (pool.device, stream.record_event() if stream is not None else None)

    def _copy_raw_staged(
        self,
        g: int,
        pool: KVPool | LatentKVPool,
        slots: list[int],
        ids: list[int],
        stream: Any,
    ) -> None:
        """Move raw blocks to the device in long DMAs, then scatter them to their places there.

        Copying each layer of each block into its place takes thousands of short transfers, and
        their set-up costs far more than the bytes. The host side is contiguous by slot (or by
        layer), so a run of neighbouring slots goes into scratch in one transfer.
        """
        torch = self._torch
        hosts = (self._k_hosts[g], self._v_hosts[g])
        layer_major = not hosts[0][0].is_contiguous()
        layers = [pool.layer_tensors(lid) for lid in self._groups[g].layer_ids]
        per_block = sum(host[0].numel() * host.element_size() for host in hosts)
        most = max(1, _RESTORE_SCRATCH_BYTES // per_block)
        for first in range(0, len(slots), most):
            part = slots[first : first + most]
            runs: list[tuple[int, int, int]] = []  # position in scratch, first slot, slots
            for at, slot in enumerate(part):
                if runs and slot == runs[-1][1] + runs[-1][2]:
                    runs[-1] = (runs[-1][0], runs[-1][1], runs[-1][2] + 1)
                else:
                    runs.append((at, slot, 1))
            where = torch.tensor(ids[first : first + most], dtype=torch.int64).pin_memory()
            index = where.to(pool.device, non_blocking=True)
            for part_of_pair, host in enumerate(hosts):
                shape = (host.size(1), len(part)) if layer_major else (len(part), host.size(1))
                scratch = torch.empty(
                    (*shape, *host.shape[2:]), dtype=host.dtype, device=pool.device
                )
                for at, slot, count in runs:
                    if layer_major:
                        for layer in range(host.size(1)):
                            scratch[layer, at : at + count].copy_(
                                host[slot : slot + count, layer], non_blocking=True
                            )
                    else:
                        scratch[at : at + count].copy_(host[slot : slot + count], non_blocking=True)
                for layer, pair in enumerate(layers):
                    target = pair[part_of_pair]
                    target.record_stream(stream)
                    target.index_copy_(
                        0, index, scratch[layer] if layer_major else scratch[:, layer]
                    )

    def flush(self) -> None:
        """Drain all submitted reads and writes before releasing their slots."""
        with self._lock:
            for g, entries in enumerate(self._inflight):
                for entry in entries.values():
                    self._wait_entry(entry)
                self._reap_completed_locked(g)
            for reads in self._reads.values():
                for event in reads.values():
                    event.synchronize()
            self._reads.clear()

    def close(self) -> None:
        """Stop accepting transfers and drain the background worker."""
        with self._lock:
            self._closed = True
        self.flush()
        self._executor.shutdown(wait=True)

    def stats(self) -> HostKVStats:
        """Return a consistent snapshot of host store occupancy and activity."""
        with self._lock:
            for g in range(len(self._groups)):
                self._reap_completed_locked(g)
            stored = len(self._slots[0]) + len(self._inflight[0])
            inflight = sum(len(m) for m in self._inflight)
            return HostKVStats(
                capacity_blocks=self._capacity,
                stored_blocks=stored,
                offloads=self._offloads,
                promotions=self._promotions,
                host_evictions=self._host_evictions,
                inflight_offloads=inflight,
                pinned_memory=self._pinned,
            )
