"""The hash chain that names a full block of KV by everything that produced it.

A block's digest depends on its tokens and on the digest of the block before it, so equal digests
mean equal prefixes, not only equal blocks. The chain starts at a **root** that folds in what makes
the stored values differ for the same tokens: the model, the compute dtype, the codec, the block
size, the cache format and the salt that isolates one tenant from another::

    root = blake2b(len(model_id) || model_id || dtype || codec || block_size ||
                   CACHE_FORMAT_VERSION || lookahead || adapter_id || weights_revision ||
                   num_loops || host_codec || len(salt) || salt)
    d_i  = blake2b(d_{i-1} || tokens of block i as little-endian uint32 || aux || block_aux[i])

The original layout omits the four fields after lookahead when their values are all
defaults. A nondefault identity uses version 2 and includes all four fields.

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
]

#: Version of the cached KV format; part of every root.
CACHE_FORMAT_VERSION: Final[int] = 1
_EXTENDED_FORMAT_VERSION: Final[int] = 2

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

    def __post_init__(self) -> None:
        require_int(self.block_size, "block_size", minimum=1)
        require_int(self.lookahead, "lookahead")
        require_int(self.num_loops, "num_loops", minimum=1)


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
    extended = bool(
        root.adapter_id or root.weights_revision or root.num_loops != 1 or root.host_codec != "raw"
    )
    hasher.update(_U32.pack(_EXTENDED_FORMAT_VERSION if extended else CACHE_FORMAT_VERSION))
    hasher.update(_U32.pack(root.lookahead))
    if extended:
        hasher.update(_field(root.adapter_id.encode()))
        hasher.update(_field(root.weights_revision.encode()))
        hasher.update(_U32.pack(root.num_loops))
        hasher.update(_field(root.host_codec.encode()))
    hasher.update(_field((salt or "").encode()))
    return hasher.digest()


def image_span_block_aux(
    image_spans: Sequence[ImageSpan],
    image_digests: Sequence[str],
    block_size: int,
) -> dict[int, bytes]:
    """Frame each image identity and geometry in the blocks that contain its tokens.

    The digest list follows the image list, so multiple spans can reuse an image.
    """
    require_int(block_size, "block_size", minimum=1)
    parts: dict[int, list[bytes]] = {}
    for span in image_spans:
        if span.image_index >= len(image_digests):
            raise ValueError("missing digest for image span")
        identity = image_digests[span.image_index]
        if not identity:
            raise ValueError("image digest must be nonempty")
        start = span.token_offset
        end = start + span.token_count
        for block in range(start // block_size, (end - 1) // block_size + 1):
            offset = start - block * block_size
            geometry = struct.pack("<qIIII", offset, span.token_count, *span.grid_thw)
            parts.setdefault(block, []).append(_field(identity.encode()) + geometry)
    return {block: b"".join(entries) for block, entries in parts.items()}


def chain_digests(
    parent: bytes,
    token_ids: Sequence[int],
    block_size: int,
    *,
    aux: bytes = b"",
    lookahead: int = 0,
    block_aux: Mapping[int, bytes] | None = None,
    first_block: int = 0,
) -> list[bytes]:
    """Digests of the full blocks of ``token_ids``, chained from ``parent``.

    Args:
        parent: The root, or the digest of the block just before ``token_ids``.
        token_ids: Tokens that start on a block boundary; a partial last block is ignored.
        block_size: Tokens per block.
        aux: Extra bytes folded into every block; empty for plain text.
        lookahead: Extra trailing tokens after each block that its KV depends on.
        block_aux: Optional per-block auxiliary bytes keyed by 0-based block index
            (for example from :func:`image_span_block_aux`). Pure-text blocks skip it.
        first_block: Index of the chunk's first block in the supplied metadata map.

    Returns:
        One digest per complete hashable block, in order.
    """
    require_int(first_block, "first_block", minimum=0)
    if block_aux and (aux or lookahead):
        raise ValueError("per-block metadata requires zero lookahead and no shared auxiliary data")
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
        metadata = block_aux.get(first_block + index) if block_aux else None
        hasher = hashlib.blake2b(
            digest_size=DIGEST_SIZE, person=b"ayaka.image" if metadata is not None else b""
        )
        hasher.update(previous)
        hasher.update(view[index * stride : (index + 1) * stride + tail])
        if aux:
            hasher.update(aux)
        if metadata is not None:
            hasher.update(_field(metadata))
        previous = hasher.digest()
        digests.append(previous)
    return digests
