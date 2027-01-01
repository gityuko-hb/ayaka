"""Which requests of a decode step begin with the same cache blocks.

The prefix cache gives requests with the same beginning the same physical blocks, so the block
tables tell which tokens they share; nothing else has to keep track of it. All of this runs on the
host, once per step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["MIN_REQUESTS", "SHARED_STAGE", "shared_places"]

#: Tokens the kernel takes at a time; common tokens are counted in them.
SHARED_STAGE: Final[int] = 16
#: Requests from which reading their common tokens once is faster (measured on an L4). Below that
#: the L2 cache already serves all but the first of them.
MIN_REQUESTS: Final[int] = 8
#: Reads that a group has to save for it, in tokens: its common tokens, for all requests but one.
_MIN_SAVED: Final[int] = 48 * 1024
#: Common tokens for each token of its own that a request has. A tile goes through those one request
#: after the other, which is slower than what the kernel for single requests does.
_MIN_RATIO: Final[int] = 2

type _Groups = list[tuple[NDArray[np.int64], int]]


def _groups(
    table: NDArray[np.int32], full: NDArray[np.int64], members: NDArray[np.int64]
) -> _Groups:
    """Groups among ``members``, whose first blocks are the same, as ``(requests, blocks)``.

    All of them may have a short beginning in common and some of them a longer one. Whichever saves
    more reads is taken.
    """
    limit = int(full[members].min())
    same = (table[members, :limit] == table[members[0], :limit]).all(axis=0)
    common = limit if bool(same.all()) else int(same.argmin())
    whole: _Groups = [(members, common)]
    longer = members[full[members] > common]
    parts = _split(table, full, longer, common) if len(longer) else []
    saved = sum((len(group) - 1) * blocks for group, blocks in parts)
    return parts if saved > (len(members) - 1) * common else whole


def _split(
    table: NDArray[np.int32], full: NDArray[np.int64], members: NDArray[np.int64], column: int
) -> _Groups:
    found: _Groups = []
    blocks = table[members, column]
    for block in np.unique(blocks):
        group = members[blocks == block]
        if block > 0 and len(group) >= MIN_REQUESTS:
            found += _groups(table, full, group)
    return found


def shared_places(
    block_table: NDArray[np.int32], kv_lengths: NDArray[np.int32], block_size: int
) -> NDArray[np.int32] | None:
    """The ``groups`` of ``ayaka_paged_decode_shared``: ``[3, requests]``, or ``None`` for none.

    Args:
        block_table: ``[requests, blocks]`` physical blocks.
        kv_lengths: ``[requests]`` cached tokens, 0 for a row without a request.
        block_size: Tokens per block.
    """
    lengths = kv_lengths.astype(np.int64)
    full = lengths // block_size
    candidates = np.flatnonzero(full)
    if len(candidates) < MIN_REQUESTS:
        return None
    places = np.zeros((3, len(lengths)), dtype=np.int32)
    places[0] = -1
    used = 0
    for group, blocks in _split(block_table, full, candidates, 0):
        tokens = blocks * block_size
        own = float(lengths[group].mean()) - tokens
        if (len(group) - 1) * tokens < _MIN_SAVED or tokens < _MIN_RATIO * own:
            continue
        end = used + len(group)
        places[0, used:end] = group
        places[1, used:end] = used
        places[2, used:end] = tokens // SHARED_STAGE
        used = end
    # A place without a request is a group of its own.
    places[1, used:] = np.arange(used, len(lengths))
    return places if used else None
