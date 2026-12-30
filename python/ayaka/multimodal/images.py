"""Decode the image formats a request may carry into plain RGB bytes.

PNG is decoded by :mod:`ayaka.multimodal.png` and needs nothing. JPEG and WebP need Pillow, from the
``images`` extra, which is imported when the first such image arrives.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any, Final

from ayaka.core.errors import CapabilityError, InvalidRequestError
from ayaka.core.multimodal import MAX_IMAGE_PIXELS
from ayaka.multimodal.png import decode_png_alpha, read_png_dimensions
from ayaka.utils.import_utils import require_module

if TYPE_CHECKING:
    from ayaka.core.multimodal import ImageInput

__all__ = ["decode_image", "read_image_dimensions"]

#: The one Pillow decoder each media type may reach.
_PILLOW_FORMATS: Final[dict[str, str]] = {"image/jpeg": "JPEG", "image/webp": "WEBP"}
#: The EXIF tag that says how the camera was held; 5 to 8 swap height and width.
_ORIENTATION: Final = 0x0112


def _open(image: ImageInput) -> Any:
    """The Pillow image after checks that need only its header; no pixel is decoded yet."""
    try:
        pil: Any = require_module(
            "PIL.Image", capability="multimodal.images", remedy="install ayaka-llm[images]"
        )
    except CapabilityError as exc:
        raise InvalidRequestError(
            f"{image.media_type} needs Pillow, which is not installed here: send image/png, or "
            "install ayaka-llm[images]"
        ) from exc
    try:
        opened = pil.open(io.BytesIO(image.data), formats=(_PILLOW_FORMATS[image.media_type],))
    except (OSError, ValueError, SyntaxError, pil.DecompressionBombError) as exc:
        raise InvalidRequestError(f"invalid {image.media_type} payload: {exc}") from exc
    width, height = opened.size
    if width < 1 or height < 1 or width * height > MAX_IMAGE_PIXELS:
        raise InvalidRequestError(
            f"{image.media_type} dimensions {width}x{height} exceed {MAX_IMAGE_PIXELS} pixels"
        )
    if getattr(opened, "n_frames", 1) != 1:
        raise InvalidRequestError(f"animated {image.media_type} images are not supported")
    return opened


def read_image_dimensions(image: ImageInput) -> tuple[int, int]:
    """``(height, width)`` as :func:`decode_image` returns them, from the header alone.

    Raises:
        InvalidRequestError: If the header is not valid, the image is too large or animated, or the
            format needs the ``images`` extra.
    """
    if image.media_type not in _PILLOW_FORMATS:
        return read_png_dimensions(image.data)
    with _open(image) as opened:
        width, height = opened.size
        turned = opened.getexif().get(_ORIENTATION, 1) in (5, 6, 7, 8)
    return (width, height) if turned else (height, width)


def decode_image(image: ImageInput) -> tuple[int, int, bytes, bytes | None]:
    """Decode to ``(height, width, rgb, alpha)``: 3 bytes a pixel, and 1 or ``None`` when opaque.

    A JPEG or WebP is turned upright by its EXIF orientation, as the processors of ``transformers``
    receive it.

    Raises:
        InvalidRequestError: As :func:`read_image_dimensions`, or if the pixel data is corrupt.
    """
    if image.media_type not in _PILLOW_FORMATS:
        return decode_png_alpha(image.data)
    with _open(image) as opened:
        ops: Any = require_module("PIL.ImageOps", capability="multimodal.images")
        try:
            upright = ops.exif_transpose(opened)
            alpha = upright.getchannel("A").tobytes() if "A" in upright.getbands() else None
            rgb = upright.convert("RGB")
        except (OSError, ValueError, SyntaxError) as exc:
            raise InvalidRequestError(f"corrupt {image.media_type} pixel data: {exc}") from exc
    width, height = rgb.size
    return height, width, rgb.tobytes(), alpha
