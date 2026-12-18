"""Block-diagonal Walsh-Hadamard transform shared by host and sealed KV codecs."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

__all__ = ["walsh_hadamard_transform"]


def _wht_block_size(head_dim: int) -> int:
    """Largest power-of-two factor of ``head_dim`` (64 for 64/192/320, 128 for 128, 256 for 256)."""
    return head_dim & -head_dim


def walsh_hadamard_transform(x: Tensor) -> Tensor:
    """Apply an orthonormal Sylvester Walsh-Hadamard transform along the last dimension.

    For non-power-of-two supported widths (192 = 3*64, 320 = 5*64), applies a block-diagonal
    orthonormal ``H_64`` across chunks, preserving exact orthonormality ``H @ H.T == I``.
    """
    dim = int(x.shape[-1])
    block = _wht_block_size(dim)
    orig_shape = x.shape
    y = x.reshape(*orig_shape[:-1], dim // block, block)
    stride = 1
    while stride < block:
        y = y.reshape(*y.shape[:-1], block // (2 * stride), 2, stride)
        left = y[..., 0, :]
        right = y[..., 1, :]
        y = left.new_empty(y.shape)
        y[..., 0, :] = left + right
        y[..., 1, :] = left - right
        y = y.reshape(*orig_shape[:-1], dim // block, block)
        stride *= 2
    y = y * (1.0 / math.sqrt(block))
    return y.reshape(orig_shape)
