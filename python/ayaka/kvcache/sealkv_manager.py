"""3-region VRAM SealKV lifecycle manager with Sink/Sealed prefix reuse and RDMA handoff.

Coordinates two :class:`~ayaka.kvcache.blocks.BlockPool` ledgers (hot raw Sink/Window blocks and
cold compressed Sealed Middle blocks) with :class:`~ayaka.kvcache.sealkv.SealKVPool` and
:class:`~ayaka.kvcache.prefix.HashPrefixCache`:

- **Sink blocks** (``0 <= blk_idx < sink_blocks``): allocated from ``raw_pool`` and registered
  under ``tier:sink:raw`` digests so requests share raw Sink blocks cleanly.
- **Sealed Middle blocks** (``sink_blocks <= blk_idx < num_full_blocks - window_blocks``):
  sealed in-place on VRAM via fused BMS+RHT kernels, registered under ``tier:sealed:<codec>``
  digests in ``sealed_pool``, and their original raw blocks are **freed immediately** back to
  ``raw_pool`` (delivering real 3.6x-6.6x VRAM savings).
- **Recent Window blocks** (last ``window_blocks`` + partial tail): kept raw in ``raw_pool``
  until they age past the window, never blocking decode on the latest token.
- **Zero-re-encode RDMA export/import**: packs a request's sealed middle blocks directly on GPU
  into 4 KiB-aligned slabs for P->D disaggregated transfer.

Importing this module does not import torch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ayaka.core.errors import CapacityError
from ayaka.kvcache.blocks import BlockPool
from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
from ayaka.kvcache.prefix.hashing import ChainRoot
from ayaka.kvcache.sealkv import (
    SEALKV_BLOCK_SIZE,
    RdmaSlabDescriptor,
    SealKVPool,
    SealKVSpec,
    SealKVUnsealPlan,
)
from ayaka.utils.math_utils import div_ceil
from ayaka.utils.torch_utils import require_torch

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor

    from ayaka.kvcache.host_store import HostKVStore
    from ayaka.kvcache.io_link import ArenaSealLog
    from ayaka.kvcache.storage.pool import KVPool

__all__ = [
    "SealKVAdmitResult",
    "SealKVGraphBuffers",
    "SealKVManagerStats",
    "SealKVSessionManager",
    "SealKVStepAdapter",
]


@dataclass(frozen=True, slots=True)
class SealKVAdmitResult:
    """Outcome of admitting a request into :class:`SealKVSessionManager`."""

    request_id: str
    matched_tokens: int
    matched_sink_blocks: int
    matched_sealed_blocks: int
    allocated_raw_blocks: int
    signed_block_table: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SealKVManagerStats:
    """Live dual-tier VRAM ledger occupancy and prefix-reuse statistics."""

    num_requests: int
    raw_used_blocks: int
    raw_free_blocks: int
    sealed_used_blocks: int
    sealed_free_blocks: int
    total_sealed_transitions: int
    prefix_sink_hits: int
    prefix_sealed_hits: int


@dataclass(slots=True)
class _RequestLedger:
    token_ids: list[int]
    salt: str | None
    signed_blocks: list[int]  # >0 raw_pool id, <0 -sealed_pool id
    registered_blocks: set[int]  # logical block indices already registered in prefix pool
    computed_tokens: int = 0
    cache_sink: bool = True
    scheduled: bool = False
    chunk_spans: list[tuple[int, int]] = field(default_factory=list[tuple[int, int]])


def _split_moe_chunk(start: int, end: int, chunk_size: int) -> list[tuple[int, int]]:
    """Split ``[start, end)`` into ``chunk_size`` pieces only when exceeding ``chunk_size``."""
    if end <= start:
        return []
    if chunk_size <= 0 or (end - start) <= chunk_size:
        return [(start, end)]
    spans: list[tuple[int, int]] = []
    cur = start
    if cur % chunk_size != 0:
        first_end = min(end, ((cur // chunk_size) + 1) * chunk_size)
        spans.append((cur, first_end))
        cur = first_end
    while cur < end:
        nxt = min(end, cur + chunk_size)
        spans.append((cur, nxt))
        cur = nxt
    return spans


@dataclass(slots=True)
class SealKVGraphBuffers:
    """Fixed-address GPU + 2-slot double-buffered pinned host staging for CUDA-Graph SealKV."""

    max_batch: int
    max_blocks: int
    block_table: Tensor
    kv_lengths: Tensor
    req_of_row: Tensor
    row_positions: Tensor
    slot_mapping: Tensor
    host_block_table: Tensor
    host_kv_lengths: Tensor
    host_row_positions: Tensor
    host_slot_mapping: Tensor
    _host_block_table_alt: Tensor
    _host_kv_lengths_alt: Tensor
    _host_row_positions_alt: Tensor
    _host_slot_mapping_alt: Tensor

    @classmethod
    def allocate(
        cls,
        *,
        max_batch: int,
        max_blocks: int,
        device: object,
    ) -> SealKVGraphBuffers:
        torch = require_torch(capability="sealkv")
        dev = torch.device(str(device))
        pin = dev.type == "cuda"
        return cls(
            max_batch=max_batch,
            max_blocks=max_blocks,
            block_table=torch.zeros((max_batch, max_blocks), dtype=torch.int32, device=dev),
            kv_lengths=torch.ones((max_batch,), dtype=torch.int32, device=dev),
            req_of_row=torch.arange(max_batch, dtype=torch.int32, device=dev),
            row_positions=torch.zeros((max_batch,), dtype=torch.int32, device=dev),
            slot_mapping=torch.full((max_batch,), -1, dtype=torch.int64, device=dev),
            host_block_table=torch.zeros(
                (max_batch, max_blocks), dtype=torch.int32, pin_memory=pin
            ),
            host_kv_lengths=torch.ones((max_batch,), dtype=torch.int32, pin_memory=pin),
            host_row_positions=torch.zeros((max_batch,), dtype=torch.int32, pin_memory=pin),
            host_slot_mapping=torch.full((max_batch,), -1, dtype=torch.int64, pin_memory=pin),
            _host_block_table_alt=torch.zeros(
                (max_batch, max_blocks), dtype=torch.int32, pin_memory=pin
            ),
            _host_kv_lengths_alt=torch.ones((max_batch,), dtype=torch.int32, pin_memory=pin),
            _host_row_positions_alt=torch.zeros((max_batch,), dtype=torch.int32, pin_memory=pin),
            _host_slot_mapping_alt=torch.full((max_batch,), -1, dtype=torch.int64, pin_memory=pin),
        )

    def host_staging_slot(self, slot: int) -> tuple[Tensor, Tensor, Tensor]:
        """Return pinned host ``(block_table, kv_lengths, row_positions)`` for ``slot & 1``."""
        if (slot & 1) == 0:
            return self.host_block_table, self.host_kv_lengths, self.host_row_positions
        return self._host_block_table_alt, self._host_kv_lengths_alt, self._host_row_positions_alt

    def host_slot_mapping_slot(self, slot: int) -> Tensor:
        """Return pinned host ``slot_mapping`` buffer for ``slot & 1``."""
        return self.host_slot_mapping if (slot & 1) == 0 else self._host_slot_mapping_alt

    def reset_for_capture(self, bucket: int) -> None:
        self.block_table[:bucket].zero_()
        self.kv_lengths[:bucket].fill_(1)
        self.row_positions[:bucket].zero_()
        self.slot_mapping[:bucket].fill_(-1)


def _allocate_blocks(pool: BlockPool, count: int, kind: str) -> list[int]:
    """Atomically allocate ``count`` blocks from ``pool`` without evicting on shortfall."""
    if count <= 0:
        return []
    if count > pool.free_count:
        raise CapacityError(f"no free {kind} block")
    allocated: list[int] = []
    try:
        for _ in range(count):
            allocated.append(pool.allocate())
    except BaseException:
        for block_id in allocated:
            pool.free(block_id)
        raise
    return allocated


class SealKVSessionManager:
    """Dual-tier paged block manager for VRAM-resident SealKV + Sink/Sealed prefix caching."""

    def __init__(
        self,
        pool: SealKVPool,
        *,
        model_id: str,
        enable_prefix_cache: bool = True,
        arena_log: ArenaSealLog | None = None,
        moe_chunk_tokens: int = 0,
    ) -> None:
        self._pool = pool
        self._spec: SealKVSpec = pool.spec
        self._arena_log = arena_log
        # BlockPool includes padding block 0 (usable IDs are 1..num_blocks-1)
        self._raw_blocks = BlockPool(pool.num_raw_blocks)
        self._sealed_blocks = BlockPool(pool.num_sealed_blocks)
        self._prefix: HashPrefixCache | None = (
            HashPrefixCache(
                ChainRoot(
                    model_id=model_id,
                    dtype=self._spec.dtype.label,
                    codec=self._spec.codec,
                    block_size=SEALKV_BLOCK_SIZE,
                    sink_blocks=self._spec.sink_blocks,
                    sealkv_seed=self._spec.seed,
                ),
                moe_chunk_tokens=moe_chunk_tokens,
            )
            if enable_prefix_cache
            else None
        )
        self._requests: dict[str, _RequestLedger] = {}
        self._pending: dict[str, tuple[list[int], str | None]] = {}
        self._sealed_transitions = 0
        self._prefix_sink_hits = 0
        self._prefix_sealed_hits = 0
        self._host: tuple[HostKVStore, KVPool] | None = None

    @property
    def pool(self) -> SealKVPool:
        return self._pool

    @property
    def spec(self) -> SealKVSpec:
        return self._spec

    @property
    def prefix_cache(self) -> HashPrefixCache | None:
        return self._prefix

    @property
    def arena_log(self) -> ArenaSealLog | None:
        """Optional L3 Seal-Once BLAKE2b Immutable NVMe Arena Log."""
        return self._arena_log

    def spill_sealed_block_to_arena(self, digest: bytes, sealed_block_id: int) -> bool:
        """Persist one committed sealed block across all layers into L3 Arena (Seal-Once)."""
        if self._arena_log is None or sealed_block_id <= 0:
            return False
        sk = self._pool.sealed_k_tensor
        sv = self._pool.sealed_v_tensor
        k_bytes = sk[:, sealed_block_id].detach().cpu().numpy().tobytes()
        v_bytes = sv[:, sealed_block_id].detach().cpu().numpy().tobytes()
        _, wrote = self._arena_log.put_seal_once(k_bytes + v_bytes, digest=digest)
        return wrote

    def restore_sealed_blocks_from_arena(self, digests: Sequence[bytes]) -> list[int | None]:
        """Restore a batch of sealed blocks from L3 Arena in one HIGH-priority IoRing batch."""
        if self._arena_log is None or not digests:
            return [None] * len(digests)
        torch = require_torch(capability="sealkv")
        payloads = self._arena_log.get_batch(digests)
        sk = self._pool.sealed_k_tensor
        sv = self._pool.sealed_v_tensor
        k_len = int(sk[:, 0].numel())
        v_len = int(sv[:, 0].numel())
        expected = k_len + v_len
        restored: list[int | None] = [None] * len(digests)
        valid_entries: list[tuple[int, bytes]] = []
        for idx, raw in enumerate(payloads):
            if raw is not None and len(raw) == expected:
                valid_entries.append((idx, raw))
        if not valid_entries:
            return restored

        dst_ids = _allocate_blocks(self._sealed_blocks, len(valid_entries), "sealed")
        try:
            for (idx, raw), dst_id in zip(valid_entries, dst_ids, strict=True):
                k_t = torch.frombuffer(bytearray(raw[:k_len]), dtype=torch.uint8).reshape(
                    sk[:, dst_id].shape
                )
                v_t = torch.frombuffer(bytearray(raw[k_len:]), dtype=torch.uint8).reshape(
                    sv[:, dst_id].shape
                )
                sk[:, dst_id].copy_(k_t, non_blocking=True)
                sv[:, dst_id].copy_(v_t, non_blocking=True)
                if self._prefix is not None:
                    self._sealed_blocks.register(dst_id, digests[idx])
                restored[idx] = dst_id
        except BaseException:
            for dst_id in dst_ids:
                self._sealed_blocks.free(dst_id)
            raise
        return restored

    def stats(self) -> SealKVManagerStats:
        raw_usable = self._raw_blocks.num_blocks - 1
        sealed_usable = self._sealed_blocks.num_blocks - 1
        return SealKVManagerStats(
            num_requests=len(self._requests),
            raw_used_blocks=raw_usable - self._raw_blocks.free_count,
            raw_free_blocks=self._raw_blocks.free_count,
            sealed_used_blocks=sealed_usable - self._sealed_blocks.free_count,
            sealed_free_blocks=self._sealed_blocks.free_count,
            total_sealed_transitions=self._sealed_transitions,
            prefix_sink_hits=self._prefix_sink_hits,
            prefix_sealed_hits=self._prefix_sealed_hits,
        )

    def register_pending(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        salt: str | None = None,
    ) -> None:
        """Record prompt tokens for a waiting request without allocating any raw VRAM blocks.

        Blocks are allocated lazily on the first scheduled prefill chunk so waiting-queue
        requests never starve running requests and long prompts (8K-256K+) never exceed the
        raw Sink/Window ring capacity.
        """
        if request_id in self._requests or request_id in self._pending:
            return
        tokens = [int(t) for t in token_ids]
        if not tokens:
            raise ValueError("token_ids must be non-empty")
        self._pending[request_id] = (tokens, salt)

    def resident_sink(self, digests: Sequence[bytes]) -> int:
        """Count contiguous raw blocks. The lossy middle depends on prefill boundaries."""
        count = 0
        for digest in digests[: self._spec.sink_blocks]:
            if self._raw_blocks.lookup(digest) is None:
                break
            count += 1
        return count

    def attach_host(self, store: HostKVStore, raw: KVPool) -> None:
        """Offload registered raw sink/window blocks and sealed middle blocks to host RAM."""
        if store.codec_name != "raw":
            raise ValueError("SealKV prefix reuse requires lossless raw host storage")
        self._host = (store, raw)

        def offload_raw(block: int, digest: bytes) -> None:
            store.offload(0, block, digest, raw)

        self._raw_blocks.set_eviction_hook(offload_raw)

    def promote_sink(self, digests: Sequence[bytes]) -> int:
        """Restore a contiguous raw prefix. Never alias the scheduler's logical block IDs."""
        host = self._host
        candidate: list[bytes] = []
        resident: dict[int, int] = {}
        missing: list[bytes] = []
        for idx, digest in enumerate(digests[: self._spec.sink_blocks]):
            block = self._raw_blocks.lookup(digest)
            if block is not None:
                resident[idx] = block
                candidate.append(digest)
            elif host is not None and host[0].has(digest):
                missing.append(digest)
                candidate.append(digest)
            else:
                break
        if not candidate:
            return 0
        held: list[int] = []
        try:
            # Touch already-resident sink blocks first so allocating missing ones cannot evict them.
            for block in resident.values():
                self._raw_blocks.touch(block)
                held.append(block)
            if not missing or host is None:
                return len(candidate)
            contiguous = 0
            with host[0].protect(missing):
                for idx, digest in enumerate(candidate):
                    if idx in resident:
                        contiguous += 1
                        continue
                    if self._raw_blocks.free_count == 0:
                        break
                    block = self._raw_blocks.allocate()
                    try:
                        restored = host[0].promote(digest, [block], [host[1]])
                        if not restored or not self._raw_blocks.register(block, digest):
                            break
                    finally:
                        if self._raw_blocks.lookup(digest) != block:
                            self._raw_blocks.free(block)
                    held.append(block)
                    contiguous += 1
            return contiguous
        finally:
            self._raw_blocks.free_chain(held)

    def pin_sink(self, digests: Sequence[bytes]) -> int:
        """Pin resident physical raw sink blocks in ``_raw_blocks`` against LRU eviction."""
        pinned = 0
        for digest in digests[: self._spec.sink_blocks]:
            block = self._raw_blocks.lookup(digest)
            if block is None:
                break
            self._raw_blocks.pin(block)
            pinned += 1
        return pinned

    def unpin_sink(self, digests: Sequence[bytes]) -> int:
        """Release one pin from each pinned physical raw sink block."""
        unpinned = 0
        for digest in digests[: self._spec.sink_blocks]:
            block = self._raw_blocks.lookup(digest)
            if block is None:
                break
            if self._raw_blocks.is_pinned(block):
                self._raw_blocks.unpin(block)
                unpinned += 1
        return unpinned

    def can_extend(self, request_id: str, total_tokens: int) -> bool:
        """Return True if ``_raw_blocks`` has room to extend ``request_id`` to ``total_tokens``."""
        req = self._requests.get(request_id)
        if req is None:
            return False
        need = div_ceil(max(1, total_tokens), SEALKV_BLOCK_SIZE)
        extra = max(0, need - len(req.signed_blocks))
        return extra <= self._raw_blocks.free_count

    def available_raw_tokens(
        self,
        request_id: str,
        computed: int,
        *,
        shared_digests: Sequence[bytes] = (),
    ) -> int:
        """Return maximum tokens ``request_id`` can hold in ``_raw_blocks`` right now."""
        req = self._requests.get(request_id)
        if req is not None:
            held = max(0, len(req.signed_blocks) * SEALKV_BLOCK_SIZE - computed)
            return held + self._raw_blocks.free_count * SEALKV_BLOCK_SIZE
        free_shared = 0
        for digest in shared_digests[: self._spec.sink_blocks]:
            block = self._raw_blocks.lookup(digest)
            if block is not None and self._raw_blocks.is_free(block):
                free_shared += 1
        usable = max(0, self._raw_blocks.free_count - free_shared)
        return usable * SEALKV_BLOCK_SIZE

    def reserve_raw(
        self,
        request_id: str,
        total_tokens: int,
        *,
        chunk_start: int | None = None,
    ) -> tuple[int, int] | None:
        """Allocate raw blocks so ``request_id`` holds room for ``total_tokens``."""
        req = self._requests.get(request_id)
        if req is None:
            return None
        need = div_ceil(max(1, total_tokens), SEALKV_BLOCK_SIZE)
        extra = max(0, need - len(req.signed_blocks))
        if extra > 0:
            try:
                new_blocks = _allocate_blocks(self._raw_blocks, extra, "raw")
            except CapacityError:
                return None
            req.signed_blocks.extend(new_blocks)
        added_spans = 0
        if (
            chunk_start is not None
            and total_tokens > chunk_start
            and self._prefix is not None
            and self._prefix.moe_chunk_tokens > 0
        ):
            spans = _split_moe_chunk(chunk_start, total_tokens, self._prefix.moe_chunk_tokens)
            req.chunk_spans.extend(spans)
            added_spans = len(spans)
        return extra, added_spans

    def rollback_raw(self, request_id: str, block_count: int, span_count: int = 0) -> None:
        """Free ``block_count`` tail blocks and drop ``span_count`` chunk spans on rollback."""
        req = self._requests.get(request_id)
        if req is None:
            return
        for _ in range(min(block_count, len(req.signed_blocks))):
            entry = req.signed_blocks.pop()
            if entry > 0:
                self._raw_blocks.free(entry)
            elif entry < 0:
                self._sealed_blocks.free(-entry)
        for _ in range(min(span_count, len(req.chunk_spans))):
            req.chunk_spans.pop()

    def activate_scheduled(
        self,
        request_id: str,
        shared: int,
        *,
        cache: bool,
        target_tokens: int = 1,
        chunk_tokens: int = 0,
    ) -> bool:
        """Pin precisely the prefix accepted by the scheduler before skipping any rows."""
        pending = self._pending.get(request_id)
        if pending is None:
            return False
        tokens, salt = pending
        if shared > self._spec.sink_blocks:
            return False
        try:
            result = self.admit(
                request_id,
                tokens,
                salt=salt,
                allocate_tokens=max(1, target_tokens),
                reuse_blocks=shared,
            )
        except CapacityError:
            return False
        if result.matched_sink_blocks != shared:
            self.suspend(request_id)
            return False
        self._requests[request_id].cache_sink = cache
        return True

    def suspend(self, request_id: str) -> None:
        """Release physical refs on preemption. A terminal event also clears pending tokens."""
        req = self._requests.pop(request_id, None)
        if req is not None:
            self._free_signed_blocks(req.signed_blocks)
            self._pending[request_id] = (req.token_ids, req.salt)

    def _free_signed_blocks(self, entries: Sequence[int]) -> None:
        for entry in entries:
            if entry > 0:
                self._raw_blocks.free(entry)
            elif entry < 0:
                self._sealed_blocks.free(-entry)

    def _activate_pending(self, request_id: str, target_tokens: int) -> None:
        pending = self._pending.get(request_id)
        if pending is None:
            return
        tokens, salt = pending
        self.admit(request_id, tokens, salt=salt, allocate_tokens=max(1, target_tokens))

    def admit(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        salt: str | None = None,
        allocate_tokens: int | None = None,
        reuse_blocks: int | None = None,
    ) -> SealKVAdmitResult:
        """Admit a request, reusing cached raw Sink and sealed BMS Middle prefix blocks.

        When ``allocate_tokens`` is given (chunked prefill), raw blocks are allocated only up
        to ``max(matched_blocks, div_ceil(allocate_tokens, 16))`` instead of the entire prompt.
        """
        if request_id in self._requests:
            raise ValueError(f"request {request_id!r} is already admitted")
        tokens = [int(t) for t in token_ids]
        if not tokens:
            raise ValueError("token_ids must be non-empty")

        total_blocks = div_ceil(len(tokens), SEALKV_BLOCK_SIZE)
        target_blocks = (
            total_blocks
            if allocate_tokens is None
            else min(total_blocks, div_ceil(max(1, allocate_tokens), SEALKV_BLOCK_SIZE))
        )
        signed_blocks: list[int] = []
        registered: set[int] = set()
        matched_sink = 0
        matched_sealed = 0

        try:
            if self._prefix is not None:
                root = self._prefix.root(salt)
                digests = self._prefix.digests(root, tokens)
                # Keep at least 1 trailing token un-matched so prefill produces first logits
                max_match = (
                    len(digests) - 1
                    if len(digests) * SEALKV_BLOCK_SIZE >= len(tokens)
                    else len(digests)
                )
                if reuse_blocks is not None:
                    max_match = min(max_match, reuse_blocks, self._spec.sink_blocks)
                for idx in range(max_match):
                    digest = digests[idx]
                    if idx < self._spec.sink_blocks:
                        hit_raw = self._raw_blocks.lookup(digest)
                        if hit_raw is None:
                            break
                        self._raw_blocks.touch(hit_raw)
                        signed_blocks.append(hit_raw)
                        registered.add(idx)
                        matched_sink += 1
                    else:
                        hit_sealed = self._sealed_blocks.lookup(digest)
                        if hit_sealed is not None:
                            self._sealed_blocks.touch(hit_sealed)
                            signed_blocks.append(-hit_sealed)
                            registered.add(idx)
                            matched_sealed += 1
                        else:
                            # Check if the block is still hot/raw in raw_pool (e.g. recent window)
                            hit_raw = self._raw_blocks.lookup(digest)
                            if hit_raw is None:
                                break
                            self._raw_blocks.touch(hit_raw)
                            signed_blocks.append(hit_raw)
                            registered.add(idx)
                            matched_sink += 1

            matched_blocks = len(signed_blocks)
            need_raw = max(0, target_blocks - matched_blocks)
            allocated_raw = _allocate_blocks(self._raw_blocks, need_raw, "raw")
            signed_blocks.extend(allocated_raw)
        except BaseException:
            self._free_signed_blocks(signed_blocks)
            raise

        self._pending.pop(request_id, None)
        self._prefix_sink_hits += matched_sink
        self._prefix_sealed_hits += matched_sealed
        computed_init = (
            len(tokens) if allocate_tokens is None else matched_blocks * SEALKV_BLOCK_SIZE
        )
        chunk_spans: list[tuple[int, int]] = []
        if (
            reuse_blocks is not None
            and self._prefix is not None
            and self._prefix.moe_chunk_tokens > 0
        ):
            moe_chunk = self._prefix.moe_chunk_tokens
            matched_end = matched_blocks * SEALKV_BLOCK_SIZE
            for pos in range(0, matched_end, moe_chunk):
                chunk_spans.append((pos, min(matched_end, pos + moe_chunk)))
            target_end = min(len(tokens), max(matched_end, allocate_tokens or len(tokens)))
            chunk_spans.extend(_split_moe_chunk(matched_end, target_end, moe_chunk))
        self._requests[request_id] = _RequestLedger(
            token_ids=tokens,
            salt=salt,
            signed_blocks=signed_blocks,
            registered_blocks=registered,
            computed_tokens=computed_init,
            scheduled=reuse_blocks is not None,
            chunk_spans=chunk_spans,
        )
        return SealKVAdmitResult(
            request_id=request_id,
            matched_tokens=matched_blocks * SEALKV_BLOCK_SIZE,
            matched_sink_blocks=matched_sink,
            matched_sealed_blocks=matched_sealed,
            allocated_raw_blocks=need_raw,
            signed_block_table=tuple(signed_blocks),
        )

    def append_tokens(self, request_id: str, new_token_ids: Sequence[int]) -> tuple[int, ...]:
        """Append decoded tokens to a request, allocating raw tail blocks as needed."""
        if request_id in self._pending:
            self._activate_pending(request_id, len(self._pending[request_id][0]))
        req = self._requests[request_id]
        appended = [int(t) for t in new_token_ids]
        need_total = div_ceil(len(req.token_ids) + len(appended), SEALKV_BLOCK_SIZE)
        extra = max(0, need_total - len(req.signed_blocks))
        new_blocks = _allocate_blocks(self._raw_blocks, extra, "raw")
        req.token_ids.extend(appended)
        # The last sampled token has no K/V until the next forward.
        computed = len(req.token_ids) - int(req.scheduled)
        req.computed_tokens = max(req.computed_tokens, computed)
        req.signed_blocks.extend(new_blocks)
        return tuple(req.signed_blocks)

    def _digests_for_request(
        self, req: _RequestLedger, tokens: Sequence[int], num_blocks: int
    ) -> list[bytes]:
        if self._prefix is None or num_blocks <= 0:
            return []
        root = self._prefix.root(req.salt)
        if self._prefix.moe_chunk_tokens and req.chunk_spans:
            limit_tokens = min(len(tokens), num_blocks * SEALKV_BLOCK_SIZE)
            active_spans = [
                (s, e) for s, e in req.chunk_spans if s < limit_tokens and e <= len(tokens)
            ]
            span_end = max((e for _, e in active_spans), default=limit_tokens)
            return self._prefix.digests(
                root,
                tokens[: max(limit_tokens, span_end)],
                chunk_spans=active_spans,
            )[:num_blocks]
        key_tokens = min(len(tokens), num_blocks * SEALKV_BLOCK_SIZE)
        chunk = self._prefix.moe_chunk_tokens
        if chunk:
            key_tokens = min(len(tokens), div_ceil(key_tokens, chunk) * chunk)
        return self._prefix.digests(root, tokens[:key_tokens])[:num_blocks]

    def block_digests(
        self,
        request_id: str,
        num_blocks: int,
        *,
        extra_tokens: Sequence[int] = (),
        extra_start: int = 0,
    ) -> list[bytes]:
        """Compute prefix digests for ``request_id`` matching its executed chunks."""
        if self._prefix is None or num_blocks <= 0:
            return []
        req = self._requests.get(request_id)
        if req is None:
            return []
        tokens = req.token_ids
        need_tokens = num_blocks * SEALKV_BLOCK_SIZE
        if len(tokens) < need_tokens and extra_tokens:
            merged = list(tokens)
            if extra_start <= len(merged):
                end_pos = extra_start + len(extra_tokens)
                if end_pos > len(merged):
                    merged.extend(int(t) for t in extra_tokens[len(merged) - extra_start :])
            tokens = merged
        return self._digests_for_request(req, tokens, num_blocks)

    def seal_eligible(
        self,
        request_id: str,
        *,
        computed_tokens: int | None = None,
    ) -> int:
        """Seal completed middle blocks past the recent window and free their raw VRAM blocks.

        Also registers completed Sink blocks in ``raw_pool`` and newly sealed Middle blocks in
        ``sealed_pool`` under their tier-tagged prefix digests. When ``computed_tokens`` is
        given (e.g. immediately after each prefill chunk), only blocks whose tokens have
        already been computed are eligible for sealing.

        Returns:
            Number of blocks transitioned from raw VRAM to sealed compressed VRAM.
        """
        req = self._requests.get(request_id)
        if req is None:
            return 0
        new_computed = (
            max(req.computed_tokens, computed_tokens)
            if computed_tokens is not None
            else req.computed_tokens
        )
        effective_tokens = min(len(req.token_ids), new_computed)
        full_blocks = min(effective_tokens // SEALKV_BLOCK_SIZE, len(req.signed_blocks))
        digests: list[bytes] = []
        if self._prefix is not None and req.cache_sink and full_blocks > 0:
            reusable = min(full_blocks, self._spec.sink_blocks) if req.scheduled else full_blocks
            digests = self._digests_for_request(req, req.token_ids[:effective_tokens], reusable)

        # 1. Register completed Sink blocks in raw_pool (tier:sink:raw)
        sink_limit = min(full_blocks, self._spec.sink_blocks)
        if self._prefix is not None:
            for idx in range(sink_limit):
                entry = req.signed_blocks[idx]
                if idx not in req.registered_blocks and entry > 0 and idx < len(digests):
                    self._raw_blocks.register(entry, digests[idx])
                    req.registered_blocks.add(idx)

        # 2. Identify completed Middle blocks past the Recent Window that are still raw
        seal_end = max(self._spec.sink_blocks, full_blocks - self._spec.window_blocks)
        to_seal_logical: list[int] = []
        src_raw_ids: list[int] = []
        dst_sealed_ids: list[int] = []
        reused_pairs: list[tuple[int, int, int]] = []

        try:
            for idx in range(self._spec.sink_blocks, seal_end):
                entry = req.signed_blocks[idx]
                if entry > 0:
                    # Deduplicate against an already-sealed identical prefix block.
                    if self._prefix is not None and idx < len(digests):
                        existing = self._sealed_blocks.lookup(digests[idx])
                        if existing is not None:
                            self._sealed_blocks.touch(existing)
                            reused_pairs.append((idx, entry, existing))
                            continue
                    to_seal_logical.append(idx)
                    src_raw_ids.append(entry)

            dst_sealed_ids = _allocate_blocks(self._sealed_blocks, len(to_seal_logical), "sealed")
            if to_seal_logical:
                torch = require_torch(capability="sealkv")
                src_t = torch.tensor(src_raw_ids, dtype=torch.int32, device=self._pool.device)
                dst_t = torch.tensor(dst_sealed_ids, dtype=torch.int32, device=self._pool.device)
                self._pool.seal_blocks_all_layers(src_t, dst_t)
        except BaseException:
            for sealed_id in dst_sealed_ids:
                self._sealed_blocks.free(sealed_id)
            for _, _, existing_sealed in reused_pairs:
                self._sealed_blocks.free(existing_sealed)
            raise

        req.computed_tokens = new_computed
        for idx, raw_id, existing_sealed in reused_pairs:
            req.signed_blocks[idx] = -existing_sealed
            req.registered_blocks.add(idx)
            self._raw_blocks.free(raw_id)
            self._prefix_sealed_hits += 1

        if not to_seal_logical:
            return len(reused_pairs)

        # Flip block_table entries to negative sealed IDs, register digests, and free raw blocks!
        for idx, raw_id, sealed_id in zip(
            to_seal_logical, src_raw_ids, dst_sealed_ids, strict=True
        ):
            req.signed_blocks[idx] = -sealed_id
            if self._prefix is not None and idx < len(digests):
                self._sealed_blocks.register(sealed_id, digests[idx])
                req.registered_blocks.add(idx)
            self._raw_blocks.free(raw_id)

        self._sealed_transitions += len(to_seal_logical)
        return len(to_seal_logical) + len(reused_pairs)

    def signed_block_table_tensor(self, request_ids: Sequence[str]) -> tuple[Tensor, Tensor]:
        """Build padded ``(block_table, kv_lengths)`` int32 tensors on the pool device."""
        torch = require_torch(capability="sealkv")
        rows = [self._requests[rid].signed_blocks for rid in request_ids]
        lens = [len(self._requests[rid].token_ids) for rid in request_ids]
        max_blks = max((len(r) for r in rows), default=1)
        padded = [r + [0] * (max_blks - len(r)) for r in rows]
        bt = torch.tensor(padded, dtype=torch.int32, device=self._pool.device)
        kv_len = torch.tensor(lens, dtype=torch.int32, device=self._pool.device)
        return bt, kv_len

    def export_rdma_sealed_blocks(
        self,
        request_id: str,
        layer_id: int,
        *,
        align_bytes: int | None = None,
    ) -> tuple[Tensor, Tensor, RdmaSlabDescriptor]:
        """Pack a request's sealed middle blocks into 4 KiB-aligned GPU RDMA slabs (zero CPU)."""
        torch = require_torch(capability="sealkv")
        req = self._requests[request_id]
        sealed_ids = [-entry for entry in req.signed_blocks if entry < 0]
        ids_t = torch.tensor(sealed_ids, dtype=torch.int32, device=self._pool.device)
        return self._pool.pack_rdma_slab(layer_id, ids_t, align_bytes=align_bytes)

    def import_rdma_sealed_blocks(
        self,
        layer_id: int,
        k_slab: Tensor,
        v_slab: Tensor,
        descriptor: RdmaSlabDescriptor,
    ) -> tuple[int, ...]:
        """Allocate destination sealed blocks and scatter incoming RDMA slabs directly on GPU."""
        torch = require_torch(capability="sealkv")
        count = len(descriptor.block_ids)
        dst_ids = _allocate_blocks(self._sealed_blocks, count, "sealed")
        try:
            dst_t = torch.tensor(dst_ids, dtype=torch.int32, device=self._pool.device)
            self._pool.unpack_rdma_slab(layer_id, k_slab, v_slab, dst_t, descriptor)
        except BaseException:
            for dst_id in dst_ids:
                self._sealed_blocks.free(dst_id)
            raise
        return tuple(dst_ids)

    def release(self, request_id: str) -> None:
        """Release all raw and sealed blocks held by a completed request (retaining prefix LRU)."""
        self._pending.pop(request_id, None)
        req = self._requests.pop(request_id, None)
        if req is None:
            return
        self._free_signed_blocks(req.signed_blocks)

    def has_request(self, request_id: str) -> bool:
        """Return True if ``request_id`` is currently tracked (active or pending)."""
        return request_id in self._requests or request_id in self._pending

    def ensure_capacity(self, request_id: str, total_tokens: int) -> None:
        """Activate a pending request or extend raw tail blocks up to ``total_tokens``."""
        if request_id in self._pending:
            self._activate_pending(request_id, total_tokens)
        req = self._requests[request_id]
        need = div_ceil(max(1, total_tokens), SEALKV_BLOCK_SIZE)
        extra = max(0, need - len(req.signed_blocks))
        req.signed_blocks.extend(_allocate_blocks(self._raw_blocks, extra, "raw"))

    def trim_tail(self, request_id: str) -> None:
        """Free any speculative tail blocks beyond committed ``len(token_ids)``."""
        req = self._requests.get(request_id)
        if req is None:
            return
        need = div_ceil(max(1, max(len(req.token_ids), req.computed_tokens)), SEALKV_BLOCK_SIZE)
        while len(req.signed_blocks) > need:
            entry = req.signed_blocks.pop()
            if entry > 0:
                self._raw_blocks.free(entry)
            elif entry < 0:
                self._sealed_blocks.free(-entry)

    def make_graph_view(
        self,
        layer_id_to_idx: Mapping[int, int],
        graph_bufs: SealKVGraphBuffers,
        bucket: int,
    ) -> SealKVStepAdapter:
        """Build a fixed-address :class:`SealKVStepAdapter` for CUDA Graph capture/replay."""
        return SealKVStepAdapter(
            pool=self._pool,
            layer_id_to_idx=layer_id_to_idx,
            block_table=graph_bufs.block_table[:bucket],
            kv_lengths=graph_bufs.kv_lengths[:bucket],
            request_of_row=graph_bufs.req_of_row[:bucket],
            row_positions=graph_bufs.row_positions[:bucket],
            is_decode=True,
            slot_mapping=graph_bufs.slot_mapping[:bucket],
            graph_mode=True,
        )

    def can_run_ahead_request(self, request_id: str) -> bool:
        """Return True if ``request_id`` can safely run one decode step ahead asynchronously.

        True for 15 of every 16 tokens (staying inside an already-allocated raw tail block
        without crossing a 16-token block boundary that triggers allocation or sealing).
        """
        req = self._requests.get(request_id)
        if req is None or not req.signed_blocks or req.signed_blocks[-1] <= 0:
            return False
        next_len = len(req.token_ids) + 1
        # Stay strictly inside current raw block so neither step N nor N+1 crosses a boundary.
        return (next_len % SEALKV_BLOCK_SIZE) != 0 and (next_len + 1) <= len(
            req.signed_blocks
        ) * SEALKV_BLOCK_SIZE

    def can_overlap_decode(
        self,
        request_ids: Sequence[str],
        start_positions: Sequence[int],
    ) -> bool:
        """Return True if all requests in a decode step stay within allocated raw tail blocks."""
        for rid, pos in zip(request_ids, start_positions, strict=True):
            req = self._requests.get(rid)
            if req is None or not req.signed_blocks or req.signed_blocks[-1] <= 0:
                return False
            kv_len = int(pos) + 1
            if kv_len > len(req.signed_blocks) * SEALKV_BLOCK_SIZE:
                return False
            if (kv_len % SEALKV_BLOCK_SIZE) == 0:
                return False
        return True

    def stage_graph_decode(
        self,
        request_ids: Sequence[str],
        kv_lengths: Sequence[int],
        positions: Sequence[int],
        bucket: int,
        graph_bufs: SealKVGraphBuffers,
        *,
        slot: int = 0,
    ) -> None:
        """Copy per-step SealKV decode metadata into fixed CUDA Graph buffers (zero alloc)."""
        count = len(request_ids)
        h_bt_full, h_len_full, h_pos_full = graph_bufs.host_staging_slot(slot)
        h_slot_full = graph_bufs.host_slot_mapping_slot(slot)
        h_bt = h_bt_full[:bucket]
        h_len = h_len_full[:bucket]
        h_pos = h_pos_full[:bucket]
        h_slot = h_slot_full[:bucket]
        h_bt_np = h_bt.numpy()
        h_len_np = h_len.numpy()
        h_pos_np = h_pos.numpy()
        h_slot_np = h_slot.numpy()
        h_bt_np.fill(0)
        h_len_np.fill(1)
        h_pos_np.fill(0)
        h_slot_np.fill(-1)
        max_blks = graph_bufs.max_blocks
        for idx in range(count):
            rid = request_ids[idx]
            kv_len = int(kv_lengths[idx])
            pos = int(positions[idx])
            self.ensure_capacity(rid, kv_len)
            blocks = self._requests[rid].signed_blocks
            n_copy = min(len(blocks), max_blks)
            if n_copy > 0:
                h_bt_np[idx, :n_copy] = blocks[:n_copy]
            h_len_np[idx] = kv_len
            h_pos_np[idx] = pos
            blk_idx = pos // SEALKV_BLOCK_SIZE
            phys = blocks[blk_idx] if blk_idx < len(blocks) else 0
            h_slot_np[idx] = (
                phys * SEALKV_BLOCK_SIZE + (pos % SEALKV_BLOCK_SIZE) if phys > 0 else -1
            )
        graph_bufs.block_table[:bucket].copy_(h_bt, non_blocking=True)
        graph_bufs.kv_lengths[:bucket].copy_(h_len, non_blocking=True)
        graph_bufs.row_positions[:bucket].copy_(h_pos, non_blocking=True)
        graph_bufs.slot_mapping[:bucket].copy_(h_slot, non_blocking=True)

    def make_step_view(
        self,
        request_ids: Sequence[str],
        layer_id_to_idx: Mapping[int, int],
        kv_lengths: Sequence[int],
        request_of_row: Tensor,
        row_positions: Tensor,
        *,
        is_decode: bool,
        host_rows: tuple[int, ...] | None = None,
    ) -> SealKVStepAdapter:
        """Construct a per-step :class:`SealKVStepAdapter` for ``ForwardContext.sealkv``."""
        for rid, length in zip(request_ids, kv_lengths, strict=True):
            self.ensure_capacity(rid, length)
        torch = require_torch(capability="sealkv")
        rows = [self._requests[rid].signed_blocks for rid in request_ids]
        has_sealed = any(b < 0 for r in rows for b in r)
        max_blks = max((len(r) for r in rows), default=1)
        padded = [r + [0] * (max_blks - len(r)) for r in rows]
        bt = torch.tensor(padded, dtype=torch.int32, device=self._pool.device)
        kv_len = torch.tensor(list(kv_lengths), dtype=torch.int32, device=self._pool.device)
        req_idx = request_of_row.long()
        pos = row_positions.long()
        phys = bt[req_idx, pos // SEALKV_BLOCK_SIZE].long()
        slot_mapping = torch.where(
            phys > 0, phys * SEALKV_BLOCK_SIZE + (pos % SEALKV_BLOCK_SIZE), -1
        ).contiguous()
        return SealKVStepAdapter(
            pool=self._pool,
            layer_id_to_idx=layer_id_to_idx,
            block_table=bt,
            kv_lengths=kv_len,
            request_of_row=request_of_row,
            row_positions=row_positions,
            is_decode=is_decode,
            slot_mapping=slot_mapping,
            has_sealed=has_sealed,
            host_rows=host_rows,
            host_lengths=tuple(int(v) for v in kv_lengths),
            unseal=(
                SealKVUnsealPlan.of(rows, self._pool.device)
                if has_sealed and not is_decode and max(host_rows or (0,)) >= 512
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class SealKVStepAdapter:
    """Implements :class:`~ayaka.ops.kvcache.SealKVStepView` for one forward step."""

    pool: SealKVPool
    layer_id_to_idx: Mapping[int, int]
    block_table: Tensor
    kv_lengths: Tensor
    request_of_row: Tensor
    row_positions: Tensor
    is_decode: bool
    slot_mapping: Tensor | None = None
    has_sealed: bool = True
    host_rows: tuple[int, ...] | None = None
    host_lengths: tuple[int, ...] | None = None
    graph_mode: bool = False
    unseal: SealKVUnsealPlan | None = None

    def has_layer(self, layer_id: int) -> bool:
        return layer_id in self.layer_id_to_idx

    def raw_store_target(self, layer_id: int) -> tuple[Tensor, Tensor, object, Tensor] | None:
        """Return ``(raw_k, raw_v, layout, slot_mapping)`` for fused QKV+RoPE+store."""
        if self.slot_mapping is None or layer_id not in self.layer_id_to_idx:
            return None
        buf = self.pool.buffers(self.layer_id_to_idx[layer_id])
        return buf.raw_k, buf.raw_v, buf.layout, self.slot_mapping

    def store_raw(self, layer_id: int, k: Tensor, v: Tensor) -> None:
        pool_idx = self.layer_id_to_idx[layer_id]
        self.pool.store_raw(
            pool_idx,
            k,
            v,
            self.block_table,
            self.request_of_row,
            self.row_positions,
            slot_mapping=self.slot_mapping,
        )

    def attend(
        self,
        layer_id: int,
        q: Tensor,
        out: Tensor,
        *,
        scale: float,
        window: int | None = None,
        sinks: Tensor | None = None,
    ) -> None:
        pool_idx = self.layer_id_to_idx[layer_id]
        if self.is_decode:
            self.pool.decode_attend(
                pool_idx,
                q,
                self.block_table,
                self.kv_lengths,
                out,
                scale=scale,
                window=window,
                sinks=sinks,
                graph_mode=self.graph_mode,
            )
        else:
            self.pool.ragged_attend(
                pool_idx,
                q,
                self.block_table,
                self.kv_lengths,
                self.request_of_row,
                self.row_positions,
                out,
                scale=scale,
                window=window,
                sinks=sinks,
                has_sealed=self.has_sealed,
                host_rows=self.host_rows,
                host_lengths=self.host_lengths,
                unseal=self.unseal,
            )
