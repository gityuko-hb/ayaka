"""The CRC32 of bytes whose parts were checksummed apart from each other.

``zlib.crc32`` continues a checksum only with the bytes that come next. Several threads that read
parts of one tensor have a checksum each, of parts that end in any order; :func:`crc32_combine`
puts two neighbours together without looking at their bytes again.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Final

__all__ = ["crc32_combine"]

#: The CRC32 polynomial of ``zlib``, lowest power in the highest bit, as all values here.
_POLYNOMIAL: Final = 0xEDB88320
_ONE: Final = 1 << 31


def _multiply(left: int, right: int) -> int:
    """The product of two polynomials over GF(2), modulo the CRC polynomial."""
    product = 0
    while left:
        if left & _ONE:
            product ^= right
        left = (left << 1) & 0xFFFFFFFF
        right = (right >> 1) ^ (_POLYNOMIAL if right & 1 else 0)
    return product


@lru_cache(maxsize=1024)
def _shift(nbytes: int) -> int:
    """``x ** (8 * nbytes)``: what ``nbytes`` more bytes multiply a checksum by."""
    result, power, bits = _ONE, _ONE >> 1, 8 * nbytes
    while bits:
        if bits & 1:
            result = _multiply(result, power)
        power = _multiply(power, power)
        bits >>= 1
    return result


def crc32_combine(first: int, second: int, second_nbytes: int) -> int:
    """``zlib.crc32(a + b)`` from ``zlib.crc32(a)``, ``zlib.crc32(b)`` and ``len(b)``."""
    if second_nbytes < 0:
        raise ValueError(f"second_nbytes must not be negative, got {second_nbytes}")
    first &= 0xFFFFFFFF
    second &= 0xFFFFFFFF
    if not first or not second_nbytes:
        return first ^ second
    return (_multiply(first, _shift(second_nbytes)) ^ second) & 0xFFFFFFFF
