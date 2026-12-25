"""Frozen SealKV v2 tables, fitted by Lloyd iterations on 131072 Gaussian
pairs (CPU torch seed 17, 50 iterations). The order and FP16 bits are wire data.
"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

from ayaka.utils.torch_utils import require_torch

if TYPE_CHECKING:
    from torch import Tensor

OCTANT32 = (
    0x3DB83F44,
    0x346B40F6,
    0x2D7B38DD,
    0x35B23AC3,
    0x333B3537,
    0x351B3767,
    0x31F23FE6,
    0x3C4040C9,
    0x2B363018,
    0x38DF4039,
    0x341D3931,
    0x31153E64,
    0x2F163A7F,
    0x3A423DE5,
    0x372238C5,
    0x2E38370F,
    0x2DA7343D,
    0x30093C1C,
    0x3F14406F,
    0x305B3D22,
    0x3B963F50,
    0x384F422F,
    0x3CCD3DED,
    0x38ED3B4E,
    0x36153C5D,
    0x3BF33CE5,
    0x36BD3D8B,
    0x38B839D0,
    0x39283CC3,
    0x3EB641EA,
    0x3AAA3BEA,
    0x38203ED9,
)
FREE16 = (
    0x3DCBBD9D,
    0xBC463F11,
    0x3AE1B549,
    0xB945BC16,
    0x2DD136E1,
    0x3B163919,
    0x3FA01CA7,
    0x3E013DFE,
    0xA86AB5B1,
    0xB577C030,
    0xB9493A5F,
    0x326B3E61,
    0xBF03BB66,
    0x3600BCCF,
    0xBF5B382B,
    0xBB2FAD1F,
)


def pair_table(bits: int) -> tuple[tuple[float, float], ...]:
    words = OCTANT32 if bits == 4 else FREE16
    return tuple(struct.unpack("<ee", struct.pack("<I", word)) for word in words)


def encode_pairs(x: Tensor, bits: int, table: Tensor) -> Tensor:
    """Exhaustive FP32 distance, first index wins ties. Pack the lower pair first."""
    torch = require_torch(capability="sealkv")
    a, b = x[..., ::2], x[..., 1::2]
    if bits == 4:
        swap = b.abs() > a.abs()
        flags = (swap.byte() << 7) | ((b < 0).byte() << 6) | ((a < 0).byte() << 5)
        a, b = torch.maximum(a.abs(), b.abs()), torch.minimum(a.abs(), b.abs())
    else:
        flags = torch.zeros_like(a, dtype=torch.uint8)
    # Bound working space independently of the codebook size.
    best = torch.full_like(a, float("inf"))
    code = torch.zeros_like(flags)
    for i in range(table.shape[0]):
        dist = (a - table[i, 0]).square() + (b - table[i, 1]).square()
        code = torch.where(dist < best, i, code)
        best = torch.minimum(best, dist)
    if bits == 4:
        return code | flags
    return code[..., ::2] | (code[..., 1::2] << 4)


def decode_pairs(codes: Tensor, bits: int, table: Tensor) -> Tensor:
    torch = require_torch(capability="sealkv")
    if bits == 2:
        ids = torch.stack((codes & 15, codes >> 4), dim=-1)
        return table[ids.long()].flatten(-3)
    z = table[(codes & 31).long()]
    z = torch.where((codes >= 128).unsqueeze(-1), z.flip(-1), z)
    neg = torch.stack((codes & 32, codes & 64), dim=-1)
    return torch.where(neg.bool(), -z, z).flatten(-2)
