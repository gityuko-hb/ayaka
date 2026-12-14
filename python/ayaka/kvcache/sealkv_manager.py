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

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ayaka.kvcache.blocks import BlockPool
from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
from ayaka.kvcache.prefix.hashing import ChainRoot
from ayaka.kvcache.sealkv import (
    SEALKV_BLOCK_SIZE,
    RdmaSlabDescriptor,
    SealKVPool,
    SealKVSpec,
)
from ayaka.utils.math_utils import div_ceil
from ayaka.utils.torch_utils import require_torch

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor

__all__ = [
    "SealKVAdmitResult",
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


class SealKVSessionManager:
    """Dual-tier paged block manager for VRAM-resident SealKV + Sink/Sealed prefix caching."""

    def __init__(
        self,
        pool: SealKVPool,
        *,
        model_id: str,
        enable_prefix_cache: bool = True,
    ) -> None:
        self._pool = pool
        self._spec: SealKVSpec = pool.spec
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
                )
            )
            if enable_prefix_cache
            else None
        )
        self._requests: dict[str, _RequestLedger] = {}
        self._sealed_transitions = 0
        self._prefix_sink_hits = 0
        self._prefix_sealed_hits = 0

    @property
    def pool(self) -> SealKVPool:
        return self._pool

    @property
    def spec(self) -> SealKVSpec:
        return self._spec

    @property
    def prefix_cache(self) -> HashPrefixCache | None:
        return self._prefix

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

    def admit(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        salt: str | None = None,
    ) -> SealKVAdmitResult:
        """Admit a request, reusing cached raw Sink and sealed BMS Middle prefix blocks."""
        if request_id in self._requests:
            raise ValueError(f"request {request_id!r} is already admitted")
        tokens = [int(t) for t in token_ids]
        if not tokens:
            raise ValueError("token_ids must be non-empty")

        total_blocks = div_ceil(len(tokens), SEALKV_BLOCK_SIZE)
        signed_blocks: list[int] = []
        registered: set[int] = set()
        matched_sink = 0
        matched_sealed = 0

        if self._prefix is not None:
            root = self._prefix.root(salt)
            digests = self._prefix.digests(root, tokens)
            # Keep at least 1 trailing token un-matched so prefill produces first logits
            max_match = (
                len(digests) - 1
                if len(digests) * SEALKV_BLOCK_SIZE >= len(tokens)
                else len(digests)
            )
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

        self._prefix_sink_hits += matched_sink
        self._prefix_sealed_hits += matched_sealed
        matched_blocks = len(signed_blocks)
        need_raw = total_blocks - matched_blocks
        for _ in range(need_raw):
            signed_blocks.append(self._raw_blocks.allocate())

        self._requests[request_id] = _RequestLedger(
            token_ids=tokens,
            salt=salt,
            signed_blocks=signed_blocks,
            registered_blocks=registered,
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
        req = self._requests[request_id]
        req.token_ids.extend(int(t) for t in new_token_ids)
        need_total = div_ceil(len(req.token_ids), SEALKV_BLOCK_SIZE)
        while len(req.signed_blocks) < need_total:
            req.signed_blocks.append(self._raw_blocks.allocate())
        return tuple(req.signed_blocks)

    def seal_eligible(self, request_id: str) -> int:
        """Seal completed middle blocks past the recent window and free their raw VRAM blocks.

        Also registers completed Sink blocks in ``raw_pool`` and newly sealed Middle blocks in
        ``sealed_pool`` under their tier-tagged prefix digests.

        Returns:
            Number of blocks transitioned from raw VRAM to sealed compressed VRAM.
        """
        req = self._requests[request_id]
        full_blocks = len(req.token_ids) // SEALKV_BLOCK_SIZE
        digests: list[bytes] = []
        if self._prefix is not None and full_blocks > 0:
            root = self._prefix.root(req.salt)
            digests = self._prefix.digests(root, req.token_ids)

        # 1. Register completed Sink blocks in raw_pool (tier:sink:raw)
        sink_limit = min(full_blocks, self._spec.sink_blocks)
        if self._prefix is not None:
            for idx in range(sink_limit):
                entry = req.signed_blocks[idx]
                if idx not in req.registered_blocks and entry > 0:
                    self._raw_blocks.register(entry, digests[idx])
                    req.registered_blocks.add(idx)

        # 2. Identify completed Middle blocks past the Recent Window that are still raw
        seal_end = max(self._spec.sink_blocks, full_blocks - self._spec.window_blocks)
        to_seal_logical: list[int] = []
        src_raw_ids: list[int] = []
        dst_sealed_ids: list[int] = []

        for idx in range(self._spec.sink_blocks, seal_end):
            entry = req.signed_blocks[idx]
            if entry > 0:
                to_seal_logical.append(idx)
                src_raw_ids.append(entry)
                dst_sealed_ids.append(self._sealed_blocks.allocate())

        if not to_seal_logical:
            return 0

        torch = require_torch(capability="sealkv")
        src_t = torch.tensor(src_raw_ids, dtype=torch.int32, device=self._pool.device)
        dst_t = torch.tensor(dst_sealed_ids, dtype=torch.int32, device=self._pool.device)
        for layer_id in range(self._spec.num_layers):
            self._pool.seal_blocks(layer_id, src_t, dst_t)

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
        return len(to_seal_logical)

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
        dst_ids = [self._sealed_blocks.allocate() for _ in range(count)]
        dst_t = torch.tensor(dst_ids, dtype=torch.int32, device=self._pool.device)
        self._pool.unpack_rdma_slab(layer_id, k_slab, v_slab, dst_t, descriptor)
        return tuple(dst_ids)

    def release(self, request_id: str) -> None:
        """Release all raw and sealed blocks held by a completed request (retaining prefix LRU)."""
        req = self._requests.pop(request_id, None)
        if req is None:
            return
        for entry in req.signed_blocks:
            if entry > 0:
                self._raw_blocks.free(entry)
            elif entry < 0:
                self._sealed_blocks.free(-entry)

    def has_request(self, request_id: str) -> bool:
        """Return True if ``request_id`` is currently tracked by this manager."""
        return request_id in self._requests

    def ensure_capacity(self, request_id: str, total_tokens: int) -> None:
        """Ensure ``request_id`` has raw tail blocks covering ``total_tokens`` (for verify)."""
        req = self._requests[request_id]
        need = div_ceil(max(1, total_tokens), SEALKV_BLOCK_SIZE)
        while len(req.signed_blocks) < need:
            req.signed_blocks.append(self._raw_blocks.allocate())

    def trim_tail(self, request_id: str) -> None:
        """Free any speculative tail blocks beyond committed ``len(token_ids)``."""
        req = self._requests.get(request_id)
        if req is None:
            return
        need = div_ceil(max(1, len(req.token_ids)), SEALKV_BLOCK_SIZE)
        while len(req.signed_blocks) > need:
            entry = req.signed_blocks.pop()
            if entry > 0:
                self._raw_blocks.free(entry)
            elif entry < 0:
                self._sealed_blocks.free(-entry)

    def make_step_view(
        self,
        request_ids: Sequence[str],
        layer_id_to_idx: Mapping[int, int],
        kv_lengths: Sequence[int],
        request_of_row: Tensor,
        row_positions: Tensor,
        *,
        is_decode: bool,
    ) -> SealKVStepAdapter:
        """Construct a per-step :class:`SealKVStepAdapter` for ``ForwardContext.sealkv``."""
        for rid, length in zip(request_ids, kv_lengths, strict=True):
            self.ensure_capacity(rid, length)
        torch = require_torch(capability="sealkv")
        rows = [self._requests[rid].signed_blocks for rid in request_ids]
        max_blks = max((len(r) for r in rows), default=1)
        padded = [r + [0] * (max_blks - len(r)) for r in rows]
        bt = torch.tensor(padded, dtype=torch.int32, device=self._pool.device)
        kv_len = torch.tensor(list(kv_lengths), dtype=torch.int32, device=self._pool.device)
        return SealKVStepAdapter(
            pool=self._pool,
            layer_id_to_idx=layer_id_to_idx,
            block_table=bt,
            kv_lengths=kv_len,
            request_of_row=request_of_row,
            row_positions=row_positions,
            is_decode=is_decode,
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

    def has_layer(self, layer_id: int) -> bool:
        return layer_id in self.layer_id_to_idx

    def store_raw(self, layer_id: int, k: Tensor, v: Tensor) -> None:
        pool_idx = self.layer_id_to_idx[layer_id]
        self.pool.store_raw(
            pool_idx,
            k,
            v,
            self.block_table,
            self.request_of_row,
            self.row_positions,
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
            )
