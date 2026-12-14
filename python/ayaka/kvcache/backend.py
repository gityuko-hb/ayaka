"""Coarse-grained KV cache and prefix-matching backends with automatic pure-Python fallback.

Provides :class:`BlockLedgerBackend` and :class:`PrefixBackend` protocols backed either by the
optional Rust extension (``ayaka_native``) or by the pure-Python :class:`BlockPool`,
:class:`BlockTable`, and :class:`HashPrefixCache`. Importing this module never requires Rust or
``torch``; when ``ayaka_native`` is absent, :func:`create_kv_backend` and
:func:`create_prefix_backend` transparently select the pure-Python backend.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import numpy as np

from ayaka.kvcache.blocks import BlockPool
from ayaka.kvcache.manager import KVCacheStats
from ayaka.kvcache.prefix.base import PrefixMatch
from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
from ayaka.kvcache.prefix.hashing import CACHE_FORMAT_VERSION, ChainRoot, chain_digests
from ayaka.kvcache.table import BlockTable
from ayaka.utils.math_utils import div_ceil

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from ayaka.core.types import RequestId, TokenId

__all__ = [
    "BlockLedgerBackend",
    "NativeBlockLedgerBackend",
    "NativePrefixBackend",
    "PrefixBackend",
    "PythonBlockLedgerBackend",
    "PythonPrefixBackend",
    "create_kv_backend",
    "create_prefix_backend",
    "native_kvcache_available",
]


class _NativePrefixMatchProto(Protocol):
    num_tokens: int
    num_blocks: int
    root: bytes
    digests: list[bytes]
    blocks: list[list[int]]


class _NativePrefixMatcherProto(Protocol):
    block_size: int
    lookahead: int

    def root_digest(self, salt: str | None = None) -> bytes: ...
    def match_and_hash(
        self,
        tokens: NDArray[np.uint32],
        bookkeeper: _NativeKVBookkeeperProto | None = None,
        salt: str | None = None,
        aux: bytes | None = None,
        block_aux: dict[int, bytes] | None = None,
    ) -> _NativePrefixMatchProto: ...


class _NativeKVStatsProto(Protocol):
    num_requests: int
    usable_blocks: list[int]
    free_blocks: list[int]
    cached_blocks: list[int]
    pinned_blocks: list[int]
    evictions: int
    lookups: int
    hit_tokens: int


class _NativeKVBookkeeperProto(Protocol):
    block_size: int
    num_groups: int

    def row_of(self, request_id: str) -> int | None: ...
    def blocks_of(self, request_id: str) -> list[list[int]]: ...
    def allocate_batch(
        self,
        requests: list[tuple[str, int, list[list[int]] | None]],
        table_out: NDArray[np.int32] | None = None,
    ) -> tuple[list[bool], list[tuple[int, int, int, int]]]: ...
    def commit_batch(
        self,
        commits: list[tuple[str, int]],
        registrations: list[tuple[str, list[bytes]]] | None = None,
    ) -> int: ...
    def free_requests(
        self,
        request_ids: list[str],
        table_out: NDArray[np.int32] | None = None,
    ) -> list[tuple[int, int, int, int]]: ...
    def rows_numpy(self) -> NDArray[np.int32]: ...
    def stats(self) -> _NativeKVStatsProto: ...
    def check_integrity(self) -> None: ...


class _AyakaNativeKVModule(Protocol):
    def NativePrefixMatcher(  # noqa: N802
        self,
        model_id: str,
        dtype: str,
        codec: str,
        block_size: int,
        lookahead: int = 0,
        adapter_id: str = "",
        weights_revision: str = "",
        num_loops: int = 1,
        host_codec: str = "raw",
        format_version: int = 2,
    ) -> _NativePrefixMatcherProto: ...

    def NativeKVBookkeeper(  # noqa: N802
        self,
        num_blocks_per_group: list[int],
        block_size: int,
        max_requests: int,
        max_blocks_per_request: int,
    ) -> _NativeKVBookkeeperProto: ...


def _load_native_module() -> _AyakaNativeKVModule | None:
    try:
        mod = importlib.import_module("ayaka_native")
    except ImportError:
        return None
    if not (hasattr(mod, "NativeKVBookkeeper") and hasattr(mod, "NativePrefixMatcher")):
        return None
    return cast("_AyakaNativeKVModule", mod)


def native_kvcache_available() -> bool:
    """Whether the optional compiled ``ayaka_native`` Rust extension is importable."""
    return _load_native_module() is not None


@runtime_checkable
class BlockLedgerBackend(Protocol):
    """Coarse-grained multi-group KV ledger and flat block-table backend."""

    @property
    def is_native(self) -> bool:
        """Whether this backend executes in compiled Rust."""
        ...

    @property
    def block_size(self) -> int:
        """Tokens per block."""
        ...

    @property
    def num_groups(self) -> int:
        """Number of KV groups tracked."""
        ...

    def allocate_batch(
        self,
        requests: Sequence[tuple[RequestId, int, tuple[tuple[int, ...], ...] | None]],
        table_out: NDArray[np.int32] | None = None,
    ) -> tuple[tuple[bool, ...], tuple[tuple[int, int, int, int], ...]]:
        """Allocate blocks for a batch of requests in one coarse call."""
        ...

    def commit_batch(
        self,
        commits: Sequence[tuple[RequestId, int]],
        registrations: Sequence[tuple[RequestId, Sequence[bytes]]] | None = None,
    ) -> int:
        """Commit tokens and optionally register newly full block digests in one call."""
        ...

    def free_requests(
        self,
        request_ids: Sequence[RequestId],
        table_out: NDArray[np.int32] | None = None,
    ) -> tuple[tuple[int, int, int, int], ...]:
        """Release all blocks and table rows of a batch of requests (leaf-first LRU)."""
        ...

    def row_of(self, request_id: RequestId) -> int | None:
        """Assigned block-table row for ``request_id``, or ``None``."""
        ...

    def blocks_of(self, request_id: RequestId) -> tuple[tuple[int, ...], ...]:
        """Block ids held by ``request_id``, per group."""
        ...

    def rows_numpy(self) -> NDArray[np.int32]:
        """Snapshot of the ``[num_groups, max_requests, max_blocks_per_request]`` table."""
        ...

    def stats(self) -> KVCacheStats:
        """O(groups) occupancy snapshot."""
        ...

    def check_integrity(self) -> None:
        """Verify ledger invariants."""
        ...


@runtime_checkable
class PrefixBackend(Protocol):
    """Coarse-grained BLAKE2b prefix hasher and multi-group matcher."""

    @property
    def is_native(self) -> bool:
        """Whether this backend executes in compiled Rust."""
        ...

    @property
    def block_size(self) -> int:
        """Tokens per block."""
        ...

    @property
    def lookahead(self) -> int:
        """Trailing lookahead tokens folded into each block digest."""
        ...

    def root_digest(self, salt: str | None = None) -> bytes:
        """Memoized root digest for ``salt``."""
        ...

    def match_and_hash(
        self,
        token_ids: Sequence[TokenId] | NDArray[np.uint32],
        bookkeeper: BlockLedgerBackend | None = None,
        *,
        salt: str | None = None,
        aux: bytes = b"",
        block_aux: Mapping[int, bytes] | None = None,
    ) -> PrefixMatch:
        """Hash ``token_ids`` and match against ``bookkeeper`` in a single coarse call."""
        ...


@dataclass(slots=True)
class _PyBookkeeperState:
    pools: tuple[BlockPool, ...]
    table: BlockTable
    committed: dict[RequestId, int]
    lookups: int = 0
    hit_tokens: int = 0


class PythonBlockLedgerBackend:
    """Pure-Python coarse-grained KV bookkeeper over :class:`BlockPool` and :class:`BlockTable`."""

    def __init__(
        self,
        num_blocks_per_group: Sequence[int],
        block_size: int,
        max_requests: int,
        max_blocks_per_request: int,
    ) -> None:
        if not num_blocks_per_group or block_size < 1:
            raise ValueError("num_blocks_per_group must be non-empty and block_size >= 1")
        self._block_size = block_size
        self._state = _PyBookkeeperState(
            pools=tuple(BlockPool(count) for count in num_blocks_per_group),
            table=BlockTable(len(num_blocks_per_group), max_requests, max_blocks_per_request),
            committed={},
        )

    @property
    def is_native(self) -> bool:
        return False

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def num_groups(self) -> int:
        return len(self._state.pools)

    @property
    def pools(self) -> tuple[BlockPool, ...]:
        """Underlying per-group :class:`BlockPool` instances."""
        return self._state.pools

    def row_of(self, request_id: RequestId) -> int | None:
        if not self._state.table.has(request_id):
            return None
        return self._state.table.row_of(request_id)

    def blocks_of(self, request_id: RequestId) -> tuple[tuple[int, ...], ...]:
        return tuple(self._state.table.blocks(request_id, g) for g in range(self.num_groups))

    def _sync_dirty(
        self,
        dirty: Sequence[tuple[int, int, int, int]],
        table_out: NDArray[np.int32] | None,
    ) -> None:
        if table_out is None:
            return
        rows = self._state.table.rows
        for g, row, start, stop in dirty:
            table_out[g, row, start:stop] = rows[g, row, start:stop]

    def _allocate_one(
        self,
        request_id: RequestId,
        num_tokens: int,
        prefix_blocks: tuple[tuple[int, ...], ...] | None,
    ) -> bool:
        st = self._state
        known = request_id in st.committed
        if prefix_blocks is not None and known:
            raise RuntimeError(f"request {request_id!r} already holds blocks; prefix invalid")
        shared = len(prefix_blocks[0]) if prefix_blocks is not None and prefix_blocks else 0
        base_tokens = st.committed[request_id] if known else shared * self._block_size
        wanted = div_ceil(base_tokens + num_tokens, self._block_size)
        if wanted > st.table.max_blocks_per_request:
            return False
        if not known and st.table.free_rows == 0:
            return False

        need: list[int] = []
        for g, pool in enumerate(st.pools):
            held = st.table.num_blocks(request_id, g) if known else shared
            extra = max(0, wanted - held)
            reused_free = (
                sum(1 for bid in prefix_blocks[g] if pool.is_free(bid))
                if prefix_blocks is not None
                else 0
            )
            if pool.free_count < extra + reused_free:
                return False
            need.append(extra)

        if not known:
            st.table.acquire(request_id)
            st.committed[request_id] = 0
            if prefix_blocks is not None:
                st.lookups += 1
                st.hit_tokens += shared * self._block_size
        if prefix_blocks is not None and shared > 0:
            for g, pool in enumerate(st.pools):
                for bid in prefix_blocks[g]:
                    pool.touch(bid)
                st.table.append(request_id, g, prefix_blocks[g])
            st.committed[request_id] = shared * self._block_size
        for g, extra in enumerate(need):
            if extra > 0:
                pool = st.pools[g]
                st.table.append(request_id, g, [pool.allocate() for _ in range(extra)])
        return True

    def allocate_batch(
        self,
        requests: Sequence[tuple[RequestId, int, tuple[tuple[int, ...], ...] | None]],
        table_out: NDArray[np.int32] | None = None,
    ) -> tuple[tuple[bool, ...], tuple[tuple[int, int, int, int], ...]]:
        granted = tuple(
            self._allocate_one(rid, num_tokens, prefix_blocks)
            for rid, num_tokens, prefix_blocks in requests
        )
        dirty = tuple(self._state.table.take_dirty())
        self._sync_dirty(dirty, table_out)
        return granted, dirty

    def commit_batch(
        self,
        commits: Sequence[tuple[RequestId, int]],
        registrations: Sequence[tuple[RequestId, Sequence[bytes]]] | None = None,
    ) -> int:
        st = self._state
        for rid, num_tokens in commits:
            next_tok = st.committed[rid] + num_tokens
            room = st.table.num_blocks(rid, 0) * self._block_size
            if next_tok > room:
                raise RuntimeError(f"request {rid!r} commits {next_tok} > room {room}")
            st.committed[rid] = next_tok
        added = 0
        if registrations is not None:
            for rid, digests in registrations:
                full_blocks = st.committed[rid] // self._block_size
                rows = self.blocks_of(rid)
                for idx, digest in enumerate(digests):
                    if idx >= full_blocks:
                        break
                    if any(pool.lookup(digest) is not None for pool in st.pools):
                        continue
                    registered_any = False
                    for g, pool in enumerate(st.pools):
                        if (
                            idx < len(rows[g])
                            and pool.digest_of(rows[g][idx]) is None
                            and pool.register(rows[g][idx], digest)
                        ):
                            registered_any = True
                    if registered_any:
                        added += 1
        return added

    def free_requests(
        self,
        request_ids: Sequence[RequestId],
        table_out: NDArray[np.int32] | None = None,
    ) -> tuple[tuple[int, int, int, int], ...]:
        st = self._state
        for rid in request_ids:
            if rid not in st.committed:
                continue
            for g, pool in enumerate(st.pools):
                pool.free_chain(st.table.blocks(rid, g))
            st.table.release(rid)
            del st.committed[rid]
        dirty = tuple(st.table.take_dirty())
        self._sync_dirty(dirty, table_out)
        return dirty

    def rows_numpy(self) -> NDArray[np.int32]:
        return self._state.table.rows.copy()

    def stats(self) -> KVCacheStats:
        st = self._state
        return KVCacheStats(
            num_requests=len(st.committed),
            usable_blocks=tuple(p.num_blocks - 1 for p in st.pools),
            free_blocks=tuple(p.free_count for p in st.pools),
            evictions=sum(p.evictions for p in st.pools),
            cached_blocks=tuple(p.cached_count for p in st.pools),
            lookups=st.lookups,
            hit_tokens=st.hit_tokens,
        )

    def check_integrity(self) -> None:
        for pool in self._state.pools:
            pool.check_integrity()


class PythonPrefixBackend:
    """Pure-Python coarse-grained prefix matcher wrapping :class:`HashPrefixCache`."""

    def __init__(self, identity: ChainRoot) -> None:
        self._cache = HashPrefixCache(identity)

    @property
    def is_native(self) -> bool:
        return False

    @property
    def block_size(self) -> int:
        return self._cache.block_size

    @property
    def lookahead(self) -> int:
        return self._cache.lookahead

    def root_digest(self, salt: str | None = None) -> bytes:
        return self._cache.root(salt)

    def match_and_hash(
        self,
        token_ids: Sequence[TokenId] | NDArray[np.uint32],
        bookkeeper: BlockLedgerBackend | None = None,
        *,
        salt: str | None = None,
        aux: bytes = b"",
        block_aux: Mapping[int, bytes] | None = None,
    ) -> PrefixMatch:
        seq: Sequence[int] = token_ids.tolist() if isinstance(token_ids, np.ndarray) else token_ids
        root = self._cache.root(salt)
        if block_aux is not None:
            digests = cast("Any", chain_digests)(
                root,
                seq,
                self._cache.block_size,
                aux=aux,
                lookahead=self._cache.lookahead,
                block_aux=dict(block_aux),
            )
        else:
            digests = chain_digests(
                root,
                seq,
                self._cache.block_size,
                aux=aux,
                lookahead=self._cache.lookahead,
            )
        if not isinstance(bookkeeper, PythonBlockLedgerBackend):
            return PrefixMatch(
                num_tokens=0,
                num_blocks=0,
                root=root,
                digests=tuple(digests),
                blocks=(),
            )
        pools = bookkeeper.pools
        matched: list[list[int]] = [[] for _ in pools]
        for digest in digests:
            ids = [bid for pool in pools if (bid := pool.lookup(digest)) is not None]
            if len(ids) != len(pools):
                if ids:
                    raise RuntimeError("a block digest is registered in some KV groups only")
                break
            for g, bid in enumerate(ids):
                matched[g].append(bid)
        count = len(matched[0]) if matched else 0
        if count and count * self._cache.block_size >= len(seq):
            count -= 1
        return PrefixMatch(
            num_tokens=count * self._cache.block_size,
            num_blocks=count,
            root=root,
            digests=tuple(digests),
            blocks=tuple(tuple(ids[:count]) for ids in matched),
        )


class NativeBlockLedgerBackend:
    """Compiled Rust :class:`BlockLedgerBackend` over ``ayaka_native.NativeKVBookkeeper``."""

    def __init__(
        self,
        num_blocks_per_group: Sequence[int],
        block_size: int,
        max_requests: int,
        max_blocks_per_request: int,
    ) -> None:
        mod = _load_native_module()
        if mod is None:
            raise RuntimeError("ayaka_native extension is not installed")
        self._inner = mod.NativeKVBookkeeper(
            list(num_blocks_per_group),
            block_size,
            max_requests,
            max_blocks_per_request,
        )

    @property
    def is_native(self) -> bool:
        return True

    @property
    def block_size(self) -> int:
        return self._inner.block_size

    @property
    def num_groups(self) -> int:
        return self._inner.num_groups

    @property
    def native_inner(self) -> _NativeKVBookkeeperProto:
        """Underlying PyO3 bookkeeper instance for zero-copy prefix matching."""
        return self._inner

    def row_of(self, request_id: RequestId) -> int | None:
        return self._inner.row_of(request_id)

    def blocks_of(self, request_id: RequestId) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(group) for group in self._inner.blocks_of(request_id))

    def allocate_batch(
        self,
        requests: Sequence[tuple[RequestId, int, tuple[tuple[int, ...], ...] | None]],
        table_out: NDArray[np.int32] | None = None,
    ) -> tuple[tuple[bool, ...], tuple[tuple[int, int, int, int], ...]]:
        payload: list[tuple[str, int, list[list[int]] | None]] = [
            (
                str(rid),
                num_tokens,
                [list(g) for g in prefix_blocks] if prefix_blocks is not None else None,
            )
            for rid, num_tokens, prefix_blocks in requests
        ]
        granted, dirty = self._inner.allocate_batch(payload, table_out)
        return tuple(granted), tuple(dirty)

    def commit_batch(
        self,
        commits: Sequence[tuple[RequestId, int]],
        registrations: Sequence[tuple[RequestId, Sequence[bytes]]] | None = None,
    ) -> int:
        regs_payload: list[tuple[str, list[bytes]]] | None = (
            [(str(rid), list(digests)) for rid, digests in registrations]
            if registrations is not None
            else None
        )
        return self._inner.commit_batch([(str(rid), n) for rid, n in commits], regs_payload)

    def free_requests(
        self,
        request_ids: Sequence[RequestId],
        table_out: NDArray[np.int32] | None = None,
    ) -> tuple[tuple[int, int, int, int], ...]:
        return tuple(self._inner.free_requests([str(rid) for rid in request_ids], table_out))

    def rows_numpy(self) -> NDArray[np.int32]:
        return self._inner.rows_numpy()

    def stats(self) -> KVCacheStats:
        s = self._inner.stats()
        return KVCacheStats(
            num_requests=s.num_requests,
            usable_blocks=tuple(s.usable_blocks),
            free_blocks=tuple(s.free_blocks),
            evictions=s.evictions,
            cached_blocks=tuple(s.cached_blocks),
            lookups=s.lookups,
            hit_tokens=s.hit_tokens,
        )

    def check_integrity(self) -> None:
        self._inner.check_integrity()


class NativePrefixBackend:
    """Compiled Rust :class:`PrefixBackend` adapter over ``ayaka_native.NativePrefixMatcher``."""

    def __init__(self, identity: ChainRoot) -> None:
        mod = _load_native_module()
        if mod is None:
            raise RuntimeError("ayaka_native extension is not installed")
        self._inner = mod.NativePrefixMatcher(
            identity.model_id,
            identity.dtype,
            identity.codec,
            identity.block_size,
            identity.lookahead,
            str(getattr(identity, "adapter_id", "")),
            str(getattr(identity, "weights_revision", "")),
            int(getattr(identity, "num_loops", 1)),
            str(getattr(identity, "host_codec", "raw")),
            CACHE_FORMAT_VERSION,
        )

    @property
    def is_native(self) -> bool:
        return True

    @property
    def block_size(self) -> int:
        return self._inner.block_size

    @property
    def lookahead(self) -> int:
        return self._inner.lookahead

    def root_digest(self, salt: str | None = None) -> bytes:
        return self._inner.root_digest(salt)

    def match_and_hash(
        self,
        token_ids: Sequence[TokenId] | NDArray[np.uint32],
        bookkeeper: BlockLedgerBackend | None = None,
        *,
        salt: str | None = None,
        aux: bytes = b"",
        block_aux: Mapping[int, bytes] | None = None,
    ) -> PrefixMatch:
        arr = np.ascontiguousarray(token_ids, dtype=np.uint32)
        native_bk = (
            bookkeeper.native_inner if isinstance(bookkeeper, NativeBlockLedgerBackend) else None
        )
        b_aux = dict(block_aux) if block_aux is not None else None
        res = self._inner.match_and_hash(
            arr,
            bookkeeper=native_bk,
            salt=salt,
            aux=aux if aux else None,
            block_aux=b_aux,
        )
        return PrefixMatch(
            num_tokens=res.num_tokens,
            num_blocks=res.num_blocks,
            root=res.root,
            digests=tuple(res.digests),
            blocks=tuple(tuple(g) for g in res.blocks),
        )


def create_kv_backend(
    num_blocks_per_group: Sequence[int],
    block_size: int,
    max_requests: int,
    max_blocks_per_request: int,
    *,
    prefer_native: bool = False,
) -> BlockLedgerBackend:
    """Create a :class:`BlockLedgerBackend`, falling back to pure Python if Rust is absent."""
    if prefer_native and native_kvcache_available():
        return NativeBlockLedgerBackend(
            num_blocks_per_group, block_size, max_requests, max_blocks_per_request
        )
    return PythonBlockLedgerBackend(
        num_blocks_per_group, block_size, max_requests, max_blocks_per_request
    )


def create_prefix_backend(
    identity: ChainRoot,
    *,
    prefer_native: bool = False,
) -> PrefixBackend:
    """Create a :class:`PrefixBackend`, falling back to pure Python if Rust is absent."""
    if prefer_native and native_kvcache_available():
        return NativePrefixBackend(identity)
    return PythonPrefixBackend(identity)
