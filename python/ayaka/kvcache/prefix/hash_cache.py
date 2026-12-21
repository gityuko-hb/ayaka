"""A prefix cache that matches full blocks by their hash chain.

:class:`HashPrefixCache` keeps no table of its own: each :class:`~ayaka.kvcache.blocks.BlockPool`
already maps a digest to the block registered under it, so a lookup walks the prompt's digests and
asks every group's pool. The first digest some group lacks ends the match.

Only full blocks are ever matched, and when the whole prompt is matched the last block is given
back, so the request still prefills at least one token (its logits produce the first output) and
the first chunk still ends on a block boundary.
"""

from __future__ import annotations

import hashlib
import struct
from typing import TYPE_CHECKING

import numpy as np

from ayaka.core.errors import EngineError
from ayaka.kvcache.prefix.base import PrefixMatch
from ayaka.kvcache.prefix.hashing import (
    DIGEST_SIZE,
    ChainRoot,
    chain_digests,
    root_digest,
    sealkv_block_aux,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.kvcache.blocks import BlockPool

__all__ = ["HashPrefixCache"]

#: Salts whose roots are remembered; a server sees few distinct salts.
_ROOT_MEMO_LIMIT = 1024
_U32 = struct.Struct("<I")


def _moe_tail_digest(prev: bytes, start: int, tokens: Sequence[int]) -> bytes:
    hasher = hashlib.blake2b(digest_size=DIGEST_SIZE)
    hasher.update(b"moe-tail-v1\0")
    hasher.update(prev)
    hasher.update(_U32.pack(start))
    hasher.update(_U32.pack(len(tokens)))
    hasher.update(np.asarray(tokens, dtype="<u4").tobytes())
    return hasher.digest()


class HashPrefixCache:
    """Matches prompts against the digests registered in the block pools.

    Args:
        identity: What the KV values depend on besides the tokens.
    """

    def __init__(self, identity: ChainRoot, *, moe_chunk_tokens: int = 0) -> None:
        if moe_chunk_tokens and (
            moe_chunk_tokens < 0
            or moe_chunk_tokens % identity.block_size
            or not identity.codec.startswith("sealkv_")
        ):
            raise ValueError("MoE chunk keys require block-aligned SealKV chunks")
        self.moe_chunk_tokens = moe_chunk_tokens
        self._identity = identity
        self._roots: dict[str, bytes] = {}

    @property
    def identity(self) -> ChainRoot:
        """The model, dtype, codec and block size every root folds in."""
        return self._identity

    @property
    def block_size(self) -> int:
        """Tokens per block."""
        return self._identity.block_size

    @property
    def lookahead(self) -> int:
        """Trailing tokens beyond each block that its digest depends on."""
        return self._identity.lookahead

    def root(self, salt: str | None) -> bytes:
        """The root digest for ``salt``, memoised."""
        key = salt or ""
        found = self._roots.get(key)
        if found is None:
            found = root_digest(self._identity, salt)
            if len(self._roots) >= _ROOT_MEMO_LIMIT:
                self._roots.clear()
            self._roots[key] = found
        return found

    def digests(
        self,
        parent: bytes,
        token_ids: Sequence[int],
        *,
        chunk_spans: Sequence[tuple[int, int]] | None = None,
    ) -> list[bytes]:
        """Digests of the full blocks of ``token_ids``, chained from ``parent``."""
        block_aux: dict[int, bytes] | None = None
        if self._identity.codec.startswith("sealkv_"):
            usable = len(token_ids) - self._identity.lookahead
            full = usable // self._identity.block_size if usable > 0 else 0
            if full > 0:
                block_aux = sealkv_block_aux(
                    full,
                    self._identity.sink_blocks,
                    sealed_codec=self._identity.codec,
                )
                # A grouped MoE GEMM can round the same token differently if
                # later tokens in its chunk select different experts. Bind even
                # the first sink block to the *whole* chunk, so restoring a
                # snapshot cannot splice in blocks from another continuation.
                if self.moe_chunk_tokens:
                    stride = self.moe_chunk_tokens // self.block_size
                    if chunk_spans is not None:
                        prev_key = parent
                        for c_start, c_end in chunk_spans:
                            if c_end <= c_start:
                                continue
                            if c_end > len(token_ids):
                                break
                            if (
                                c_start % self.moe_chunk_tokens == 0
                                and c_end - c_start == self.moe_chunk_tokens
                            ):
                                key = chain_digests(
                                    prev_key,
                                    token_ids[c_start:c_end],
                                    self.moe_chunk_tokens,
                                )[0]
                            else:
                                key = _moe_tail_digest(prev_key, c_start, token_ids[c_start:c_end])
                            prev_key = key
                            first_blk = c_start // self.block_size
                            if first_blk < full:
                                block_aux[first_blk] += b"moe-chunk-v2" + key
                    else:
                        chunks = chain_digests(parent, token_ids, self.moe_chunk_tokens)
                        for index, key in enumerate(chunks):
                            block_aux[index * stride] += b"moe-chunk-v2" + key
                        tail_start = len(chunks) * self.moe_chunk_tokens
                        if full > len(chunks) * stride and tail_start < len(token_ids):
                            prev_key = chunks[-1] if chunks else parent
                            tail_key = _moe_tail_digest(
                                prev_key, tail_start, token_ids[tail_start:]
                            )
                            block_aux[len(chunks) * stride] += b"moe-chunk-v2" + tail_key
        return chain_digests(
            parent,
            token_ids,
            self._identity.block_size,
            lookahead=self._identity.lookahead,
            block_aux=block_aux,
        )

    def match(
        self, pools: Sequence[BlockPool], token_ids: Sequence[int], salt: str | None
    ) -> PrefixMatch:
        """The longest run of full prompt blocks every group still holds.

        Raises:
            EngineError: If a digest is registered in some groups and not in others; groups
                register together, so that is broken bookkeeping, not a miss.
        """
        root = self.root(salt)
        digests = self.digests(root, token_ids)
        matched: list[list[int]] = [[] for _ in pools]
        for digest in digests:
            ids = [block_id for pool in pools if (block_id := pool.lookup(digest)) is not None]
            if len(ids) != len(pools):
                if ids:
                    raise EngineError("a block digest is registered in some KV groups only")
                break
            for group, block_id in enumerate(ids):
                matched[group].append(block_id)
        count = len(matched[0]) if matched else 0
        if count and count * self.block_size >= len(token_ids):
            count -= 1
        return PrefixMatch(
            num_tokens=count * self.block_size,
            num_blocks=count,
            root=root,
            digests=tuple(digests),
            blocks=tuple(tuple(ids[:count]) for ids in matched),
        )
