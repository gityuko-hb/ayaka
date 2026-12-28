"""Cut a checkpoint into stretches of file that can be read independently of each other.

A stripe is one read: consecutive bytes of one file that hold whole tensors, or some rows of a
tensor that is too large for one stripe. Several threads can take stripes in file order from one
queue. A checkpoint in a single file is then read as many ways at once as one in fifty shards, and
no thread is left alone with the largest shard.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

    from ayaka.weights.tensor import TensorRef

__all__ = ["STRIPE_BYTES", "Stripe", "TensorPiece", "plan_stripes", "split_tensor"]

#: What one stripe holds at most, unless a single tensor that must arrive whole is larger.
STRIPE_BYTES: Final = 16 * 2**20
#: Unwanted bytes that are read along rather than ending a stripe.
_GAP_BYTES: Final = 2**20


@dataclass(frozen=True, slots=True)
class TensorPiece:
    """Bytes of a stored tensor that arrive together: all of them, or whole rows.

    Attributes:
        name: What the model calls the tensor.
        ref: The tensor.
        start: Where the piece begins, from the first byte of the tensor.
        nbytes: Its length.
    """

    name: str
    ref: TensorRef
    start: int
    nbytes: int

    @property
    def offset(self) -> int:
        """Where the piece begins in the file."""
        return self.ref.offset + self.start

    @property
    def is_whole(self) -> bool:
        """Whether this is all of the tensor."""
        return self.nbytes == self.ref.nbytes


@dataclass(frozen=True, slots=True)
class Stripe:
    """``nbytes`` of ``path`` from ``offset``, and the pieces inside, in file order."""

    path: Path
    offset: int
    nbytes: int
    pieces: tuple[TensorPiece, ...]


def split_tensor(
    name: str, ref: TensorRef, *, row_bytes: int | None, limit: int = STRIPE_BYTES
) -> Iterator[TensorPiece]:
    """The pieces of a tensor: one, or runs of rows of at most ``limit`` bytes.

    Args:
        name: What the model calls the tensor.
        ref: The tensor.
        row_bytes: Bytes that may not be separated, or ``None`` when all of them belong together.
        limit: Most bytes of a piece that can be split further.
    """
    if row_bytes is None or ref.nbytes <= limit:
        yield TensorPiece(name, ref, 0, ref.nbytes)
        return
    require_int(row_bytes, "row_bytes", minimum=1)
    step = max(1, limit // row_bytes) * row_bytes
    for start in range(0, ref.nbytes, step):
        yield TensorPiece(name, ref, start, min(step, ref.nbytes - start))


def plan_stripes(pieces: Iterable[TensorPiece], *, limit: int = STRIPE_BYTES) -> list[Stripe]:
    """Group pieces that lie next to each other into stripes of at most ``limit`` bytes.

    Empty pieces are left out: there is nothing to read for them. The stripes are in file order.
    """
    stripes: list[Stripe] = []
    group: list[TensorPiece] = []

    def finish() -> None:
        if group:
            first, last = group[0], group[-1]
            size = last.offset + last.nbytes - first.offset
            stripes.append(Stripe(first.ref.path, first.offset, size, tuple(group)))
            group.clear()

    ordered = sorted(
        (piece for piece in pieces if piece.nbytes),
        key=lambda piece: (str(piece.ref.path), piece.offset),
    )
    for piece in ordered:
        if group:
            first, last = group[0], group[-1]
            end = last.offset + last.nbytes
            if (
                piece.ref.path != first.ref.path
                or piece.offset - end > _GAP_BYTES
                or piece.offset + piece.nbytes - first.offset > limit
            ):
                finish()
        group.append(piece)
    finish()
    return stripes
