"""How a PNG becomes Inkling 2's pixel squares: padding, scale and what shows through."""

from __future__ import annotations

import struct
import zlib
from typing import Any

import pytest

from ayaka.core.errors import InvalidRequestError
from ayaka.core.multimodal import ImageInput, VisionSpec
from ayaka.multimodal.png import decode_png_alpha, decode_png_rgb, encode_png_rgb

torch: Any = pytest.importorskip("torch")

from ayaka.multimodal.preprocess import image_token_count, preprocess_inkling2  # noqa: E402

pytestmark = pytest.mark.unit

SPEC = VisionSpec(family="inkling2", image_token_id=7, patch_size=20, spatial_merge_size=2)
_ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2))
_ADAM7_PASSES = (*_ADAM7, (0, 1, 1, 2))


def _png(
    rows: list[list[bytes]], color: int, *, depth: int = 8, interlace: bool = False, **chunks: bytes
) -> bytes:
    """A PNG whose pixels are the given bytes, unfiltered."""

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload)
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    height, width = len(rows), len(rows[0])
    passes = _ADAM7_PASSES if interlace else ((0, 0, 1, 1),)
    raw = b"".join(
        b"\0" + b"".join(row[x0::dx])
        for x0, y0, dx, dy in passes
        if x0 < width
        for row in rows[y0::dy]
    )
    header = struct.pack(">IIBBBBB", width, height, depth, color, 0, 0, int(interlace))
    middle = b"".join(chunk(name.encode(), payload) for name, payload in chunks.items())
    body = chunk(b"IHDR", header) + middle + chunk(b"IDAT", zlib.compress(raw))
    return b"\x89PNG\r\n\x1a\n" + body + chunk(b"IEND", b"")


def _on_board(value: int, alpha: int, row: int, col: int) -> int:
    board = 204 if (row // 8 + col // 8) % 2 == 0 else 153
    return (value * alpha + board * (255 - alpha) + 127) // 255


def test_squares_are_padded_at_the_right_and_the_bottom() -> None:
    width, height = 41, 3
    pixels = bytes(range(256))[: width * height] * 3
    squares, rows, cols = preprocess_inkling2(
        ImageInput(encode_png_rgb(width, height, pixels)), SPEC
    )

    assert (rows, cols) == (1, 2)
    assert squares.shape == (2, 40, 40, 3)
    assert image_token_count(height, width, SPEC) == (2, (1, 2, 4))
    padding = -1 / 255 * 2 - 1
    assert squares[0, 0, 0].tolist() == pytest.approx([v / 255 * 2 - 1 for v in pixels[:3]])
    assert squares[1, 0, 0].tolist() == pytest.approx([v / 255 * 2 - 1 for v in pixels[120:123]])
    assert squares[1, 0, 1].tolist() == pytest.approx([padding] * 3)
    assert squares[0, 3, 0].tolist() == pytest.approx([padding] * 3)


@pytest.mark.parametrize("interlace", [False, True])
@pytest.mark.parametrize("color", [4, 6])
@pytest.mark.parametrize("depth", [8, 16])
def test_transparent_pixels_show_the_checkerboard(color: int, depth: int, interlace: bool) -> None:
    low = b"\x5a" if depth == 16 else b""  # the low byte of a 16-bit sample does not count

    def pixel(row: int, col: int) -> tuple[list[int], int]:
        value, alpha = (7 * row + 3 * col) % 256, (31 * row + 17 * col) % 256
        return ([value] * 3 if color == 4 else [value, 255 - value, 9]), alpha

    def stored(row: int, col: int) -> bytes:
        value, alpha = pixel(row, col)
        return b"".join(bytes([v]) + low for v in (*(value[:1] if color == 4 else value), alpha))

    height, width = 18, 21
    data = _png(
        [[stored(r, c) for c in range(width)] for r in range(height)],
        color,
        depth=depth,
        interlace=interlace,
    )
    squares, _, _ = preprocess_inkling2(ImageInput(data), SPEC)

    found = torch.round((squares[0, :height, :width] + 1) / 2 * 255).int()
    for row in range(height):
        for col in range(width):
            value, alpha = pixel(row, col)
            assert found[row, col].tolist() == [_on_board(v, alpha, row, col) for v in value]


@pytest.mark.parametrize("interlace", [False, True])
def test_a_palette_can_be_transparent(interlace: bool) -> None:
    palette = bytes([10, 20, 30, 40, 50, 60, 70, 80, 90])
    rows = [[bytes([(r + c) % 3]) for c in range(9)] for r in range(9)]
    data = _png(rows, 3, interlace=interlace, PLTE=palette, tRNS=bytes([0, 128]))
    height, width, rgb, alpha = decode_png_alpha(data)

    assert alpha is not None
    assert (height, width) == (9, 9)
    # A colour past the end of tRNS is opaque.
    assert list(alpha) == [(0, 128, 255)[(r + c) % 3] for r in range(9) for c in range(9)]
    assert decode_png_rgb(data) == (height, width, rgb)


def test_an_opaque_picture_has_no_alpha() -> None:
    assert decode_png_alpha(encode_png_rgb(2, 1, bytes(6)))[3] is None
    assert decode_png_alpha(_png([[b"\0"]], 3, PLTE=bytes(3)))[3] is None


def test_one_transparent_colour_is_refused_and_not_ignored() -> None:
    data = _png([[b"\x05"]], 0, tRNS=b"\0\x05")
    with pytest.raises(InvalidRequestError, match="one transparent colour"):
        preprocess_inkling2(ImageInput(data), SPEC)
    # The families that drop transparency still read it.
    assert decode_png_rgb(data) == (1, 1, b"\x05\x05\x05")
