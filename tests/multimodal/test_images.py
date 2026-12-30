"""JPEG and WebP input: decoding, orientation, refusals, and the path without Pillow."""

from __future__ import annotations

import base64
import io
import sys
from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")
pil: Any = pytest.importorskip("PIL.Image")

from ayaka.core.errors import InvalidRequestError  # noqa: E402
from ayaka.core.multimodal import ImageInput, VisionSpec  # noqa: E402
from ayaka.multimodal.images import decode_image, read_image_dimensions  # noqa: E402
from ayaka.multimodal.png import decode_data_url_image, encode_png_rgb  # noqa: E402
from ayaka.multimodal.preprocess import preprocess_inkling2  # noqa: E402

pytestmark = pytest.mark.unit

RED, BLUE = (200, 20, 20), (20, 20, 200)


def _halves(mode: str = "RGB", size: tuple[int, int] = (48, 32)) -> Any:
    """Red on the left, blue on the right."""
    image = pil.new("RGB", size, RED)
    image.paste(BLUE, (size[0] // 2, 0, size[0], size[1]))
    return image.convert(mode)


def _encoded(image: Any, kind: str, **options: Any) -> ImageInput:
    out = io.BytesIO()
    image.save(out, kind, **options)
    return ImageInput(out.getvalue(), f"image/{kind.lower()}")


def _near(pixel: bytes, colour: tuple[int, int, int]) -> bool:
    return all(abs(a - b) <= 12 for a, b in zip(pixel, colour, strict=True))


@pytest.mark.parametrize("mode", ["RGB", "CMYK"])
def test_jpeg_keeps_size_and_colours(mode: str) -> None:
    image = _encoded(_halves(mode), "JPEG", quality=95)
    height, width, rgb, alpha = decode_image(image)
    assert (height, width) == read_image_dimensions(image) == (32, 48)
    assert alpha is None
    assert len(rgb) == 32 * 48 * 3
    assert _near(rgb[:3], RED)
    assert _near(rgb[47 * 3 : 48 * 3], BLUE)


def test_lossless_webp_equals_the_same_png() -> None:
    picture = _halves()
    png = ImageInput(encode_png_rgb(48, 32, picture.tobytes()))
    webp = _encoded(picture, "WEBP", lossless=True)
    assert decode_image(webp) == decode_image(png)
    spec = VisionSpec(family="inkling2", image_token_id=1, patch_size=8, spatial_merge_size=2)
    (a, *size_a), (b, *size_b) = preprocess_inkling2(webp, spec), preprocess_inkling2(png, spec)
    assert size_a == size_b
    assert torch.equal(a, b)


def test_webp_keeps_its_transparency() -> None:
    picture = pil.new("RGBA", (4, 2), (10, 20, 30, 255))
    picture.putpixel((3, 1), (10, 20, 30, 0))
    _, _, _, alpha = decode_image(_encoded(picture, "WEBP", lossless=True))
    assert alpha == b"\xff" * 7 + b"\0"


def test_exif_orientation_turns_the_picture_upright() -> None:
    exif = pil.Exif()
    exif[0x0112] = 6  # the camera was turned: show it rotated by 90 degrees clockwise
    image = _encoded(_halves(), "JPEG", quality=95, exif=exif)
    height, width, rgb, _ = decode_image(image)
    assert (height, width) == read_image_dimensions(image) == (48, 32)
    assert _near(rgb[:3], RED)  # the left half is now the top
    assert _near(rgb[-3:], BLUE)


def test_animated_and_oversized_images_are_refused_from_the_header() -> None:
    frames = [pil.new("RGB", (8, 8), colour) for colour in (RED, BLUE)]
    moving = _encoded(frames[0], "WEBP", save_all=True, append_images=frames[1:])
    with pytest.raises(InvalidRequestError, match="animated"):
        read_image_dimensions(moving)
    large = _encoded(pil.new("L", (8192, 4096)), "JPEG", quality=5)
    with pytest.raises(InvalidRequestError, match="exceed"):
        read_image_dimensions(large)


@pytest.mark.parametrize("kind", ["JPEG", "WEBP"])
def test_corrupt_files_are_invalid_requests(kind: str) -> None:
    good = _encoded(_halves(size=(256, 256)), kind).data
    with pytest.raises(InvalidRequestError):
        decode_image(ImageInput(good[: len(good) // 2], f"image/{kind.lower()}"))


def test_the_payload_must_be_what_the_media_type_says() -> None:
    jpeg = _encoded(_halves(), "JPEG").data
    for wrong in ("image/webp", "image/png"):
        with pytest.raises(InvalidRequestError, match="valid"):
            ImageInput(jpeg, wrong)
    with pytest.raises(InvalidRequestError, match="unsupported image media type"):
        ImageInput(b"GIF89a", "image/gif")


def test_data_urls_carry_jpeg() -> None:
    data = _encoded(_halves(), "JPEG").data
    parsed = decode_data_url_image(f"data:image/jpeg;base64,{base64.b64encode(data).decode()}")
    assert parsed == ImageInput(data, "image/jpeg")


def test_without_pillow_only_png_works(monkeypatch: pytest.MonkeyPatch) -> None:
    jpeg = _encoded(_halves(), "JPEG")
    monkeypatch.setitem(sys.modules, "PIL.Image", None)
    with pytest.raises(InvalidRequestError, match=r"ayaka-llm\[images\]"):
        read_image_dimensions(jpeg)
    assert read_image_dimensions(ImageInput(encode_png_rgb(2, 1, bytes(6)))) == (1, 2)
