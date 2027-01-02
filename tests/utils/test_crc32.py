"""Checksums of parts give the checksum of the whole, wherever it was cut."""

from __future__ import annotations

import random
import zlib

import pytest

from ayaka.utils.crc32 import crc32_combine

pytestmark = pytest.mark.unit


def test_any_cut_gives_the_checksum_of_the_whole() -> None:
    rng = random.Random(7)  # noqa: S311  # reproducible data, no secrets
    for _ in range(2000):
        data = rng.randbytes(rng.randrange(9000))
        cuts = sorted(rng.randrange(len(data) + 1) for _ in range(rng.randrange(6)))
        total = 0
        for start, end in zip([0, *cuts], [*cuts, len(data)], strict=True):
            total = crc32_combine(total, zlib.crc32(data[start:end]), end - start)
        assert total == zlib.crc32(data)


@pytest.mark.parametrize("nbytes", [0, 1, 4095, 4096, 4097, 2**24, 2**24 + 1])
def test_lengths_that_readers_use(nbytes: int) -> None:
    head, tail = b"\x80weights", bytes(nbytes)
    combined = crc32_combine(zlib.crc32(head), zlib.crc32(tail), nbytes)
    assert combined == zlib.crc32(head + tail)


def test_a_negative_length_is_refused() -> None:
    with pytest.raises(ValueError, match="negative"):
        crc32_combine(0, 0, -1)


def test_zero_inputs_and_32bit_mask() -> None:
    assert crc32_combine(0x12345678, 0, 0) == 0x12345678
    assert crc32_combine(0, 0x89ABCDEF, 16_777_216) == 0x89ABCDEF
    assert crc32_combine(0x1_0000_0000, -1, 0) == 0xFFFFFFFF
