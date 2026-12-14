"""The hash chain that names a full block of KV by everything that produced it.

A block's digest depends on its tokens and on the digest of the block before it, so equal digests
mean equal prefixes, not only equal blocks. The chain starts at a **root** that folds in what makes
the stored values differ for the same tokens: the model, the compute dtype, the codec, the block
size, the cache format and the salt that isolates one tenant from another::

    root = blake2b(len(model_id) || model_id || dtype || codec || block_size ||
                   CACHE_FORMAT_VERSION || lookahead || adapter_id || weights_revision ||
                   num_loops || host_codec || len(salt) || salt)
    d_i  = blake2b(d_{i-1} || tokens of block i as little-endian uint32 || aux || block_aux[i])

Every integer is little-endian and every variable-length field carries its length, so two
different inputs never concatenate to the same bytes. Digests are 16 bytes of BLAKE2b from the
standard library. Tokens become bytes in one NumPy call per prompt, never a Python loop over
tokens; the per-block loop only hashes slices of that buffer.

Bump :data:`CACHE_FORMAT_VERSION` whenever a change makes the KV for the same tokens differ (a
kernel, a codec, the weights layout): cached blocks are never migrated, a new version simply
stops matching the old ones.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ayaka.core.multimodal import ImageSpan

__all__ = [
    "CACHE_FORMAT_VERSION",
    "DIGEST_SIZE",
    "ChainRoot",
    "chain_digests",
    "image_span_block_aux",
    "root_digest",
    "sealkv_block_aux",
]

#: Version of the cached KV format; part of every root.
CACHE_FORMAT_VERSION: Final[int] = 2

#: Bytes of one digest.
DIGEST_SIZE: Final[int] = 16

_U32: Final = struct.Struct("<I")


@dataclass(frozen=True, slots=True)
class ChainRoot:
    """What a root digest is made of, apart from the salt.

    Attributes:
        model_id: Identity of the loaded weights (source and architecture fingerprint).
        dtype: Label of the compute dtype the values are stored in, such as ``"fp16"``.
        codec: The KV codec, such as ``"raw"``.
        block_size: Tokens per block.
        lookahead: Tokens beyond the block a digest depends on; 0 for plain text.
        adapter_id: Active LoRA / adapter identifier (empty for base weights).
        weights_revision: Optional checkpoint / weight revision tag.
        num_loops: Recurrent transformer loop count (1 for standard non-looped models).
        host_codec: Host-RAM KV codec name (``"raw"``, ``"fp8"``, ``"wht_int4"``).
        sink_blocks: Number of leading Sink blocks kept uncompressed in SealKV (0 when unused).
        sealkv_seed: Deterministic Rademacher sign seed for SealKV RHT (0 when unused).
    """

    model_id: str
    dtype: str
    codec: str
    block_size: int
    lookahead: int = 0
    adapter_id: str = ""
    weights_revision: str = ""
    num_loops: int = 1
    host_codec: str = "raw"
    sink_blocks: int = 0
    sealkv_seed: int = 0

    def __post_init__(self) -> None:
        require_int(self.block_size, "block_size", minimum=1)
        require_int(self.lookahead, "lookahead")
        require_int(self.num_loops, "num_loops", minimum=1)
        require_int(self.sink_blocks, "sink_blocks", minimum=0)
        require_int(self.sealkv_seed, "sealkv_seed", minimum=0)


def _field(data: bytes) -> bytes:
    return _U32.pack(len(data)) + data


def root_digest(root: ChainRoot, salt: str | None) -> bytes:
    """The digest every chain of this model, format and salt starts from.

    ``None`` and the empty salt are the same tenant.
    """
    hasher = hashlib.blake2b(digest_size=DIGEST_SIZE)
    hasher.update(_field(root.model_id.encode()))
    hasher.update(_field(root.dtype.encode()))
    hasher.update(_field(root.codec.encode()))
    hasher.update(_U32.pack(root.block_size))
    hasher.update(_U32.pack(CACHE_FORMAT_VERSION))
    hasher.update(_U32.pack(root.lookahead))
    hasher.update(_field(root.adapter_id.encode()))
    hasher.update(_field(root.weights_revision.encode()))
    hasher.update(_U32.pack(root.num_loops))
    hasher.update(_field(root.host_codec.encode()))
    if root.sink_blocks > 0 or root.sealkv_seed > 0:
        hasher.update(_U32.pack(root.sink_blocks))
        hasher.update(_U32.pack(root.sealkv_seed))
    hasher.update(_field((salt or "").encode()))
    return hasher.digest()


def image_span_block_aux(
    image_spans: Sequence[ImageSpan],
    image_digests: Sequence[str],
    block_size: int,
) -> dict[int, bytes]:
    """Build per-block auxiliary bytes for blocks overlapping multimodal :class:`ImageSpan` ranges.

    Only blocks that intersect at least one ``ImageSpan`` receive an entry
    ``mm:<img_sha256>:<offset_in_media>``; pure-text blocks are omitted (zero overhead).
    """
    require_int(block_size, "block_size", minimum=1)
    if len(image_spans) != len(image_digests):
        raise ValueError(
            f"image_spans ({len(image_spans)}) and image_digests ({len(image_digests)}) "
            "must have the same length"
        )
    parts: dict[int, list[bytes]] = {}
    for span, img_sha256 in zip(image_spans, image_digests, strict=True):
        start_tok = span.token_offset
        end_tok = span.token_offset + span.token_count
        if end_tok <= start_tok:
            continue
        first_blk = start_tok // block_size
        last_blk = (end_tok - 1) // block_size
        for blk_idx in range(first_blk, last_blk + 1):
            blk_start = blk_idx * block_size
            offset_in_media = max(0, blk_start - start_tok)
            entry = f"mm:{img_sha256}:{offset_in_media}".encode()
            parts.setdefault(blk_idx, []).append(_field(entry))
    return {blk_idx: b"".join(entries) for blk_idx, entries in parts.items()}


def sealkv_block_aux(
    num_blocks: int,
    sink_blocks: int,
    *,
    sealed_codec: str,
) -> dict[int, bytes]:
    """Build per-block auxiliary tags distinguishing Sink (raw) vs. Sealed (BMS) blocks.

    Because SealKV computes each completed 16-token block's BMS mean via a deterministic
    pairwise FP32 reduction, every sealed middle block is a pure function of its prefix
    block tokens. Tagging ``blk_idx < sink_blocks`` as ``tier:sink:raw`` and
    ``blk_idx >= sink_blocks`` as ``tier:sealed:<sealed_codec>`` prevents any digest
    collision between raw Sink blocks and compressed Sealed blocks while allowing 100%
    cross-request reuse of both tiers in :class:`~ayaka.kvcache.prefix.HashPrefixCache`.
    """
    require_int(num_blocks, "num_blocks", minimum=0)
    require_int(sink_blocks, "sink_blocks", minimum=0)
    if not sealed_codec:
        raise ValueError("sealed_codec must be a non-empty string")
    sink_tag = _field(b"tier:sink:raw")
    sealed_tag = _field(f"tier:sealed:{sealed_codec}".encode())
    return {idx: (sink_tag if idx < sink_blocks else sealed_tag) for idx in range(num_blocks)}


def chain_digests(
    parent: bytes,
    token_ids: Sequence[int],
    block_size: int,
    *,
    aux: bytes = b"",
    lookahead: int = 0,
    block_aux: Mapping[int, bytes] | None = None,
) -> list[bytes]:
    """Digests of the full blocks of ``token_ids``, chained from ``parent``.

    Args:
        parent: The root, or the digest of the block just before ``token_ids``.
        token_ids: Tokens that start on a block boundary; a partial last block is ignored.
        block_size: Tokens per block.
        aux: Extra bytes folded into every block; empty for plain text.
        lookahead: Extra trailing tokens after each block that its KV depends on.
        block_aux: Optional per-block auxiliary bytes keyed by 0-based block index
            (for example from :func:`image_span_block_aux`); pure-text blocks skip it.

    Returns:
        One digest per complete hashable block, in order.
    """
    usable = len(token_ids) - lookahead
    full = usable // block_size if usable > 0 else 0
    if full == 0:
        return []
    data = np.asarray(token_ids[: full * block_size + lookahead], dtype="<u4").tobytes()
    stride = 4 * block_size
    tail = 4 * lookahead
    view = memoryview(data)
    digests: list[bytes] = []
    previous = parent
    for index in range(full):
        hasher = hashlib.blake2b(previous, digest_size=DIGEST_SIZE)
        hasher.update(view[index * stride : (index + 1) * stride + tail])
        if aux:
            hasher.update(aux)
        if block_aux is not None:
            per_block = block_aux.get(index)
            if per_block:
                hasher.update(per_block)
        previous = hasher.digest()
        digests.append(previous)
    return digests
