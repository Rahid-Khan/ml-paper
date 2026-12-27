"""Consistent RGB decoding and resizing for training and inference."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 24_000_000


def read_upload(content: bytes) -> Image.Image:
    if not content or len(content) > MAX_BYTES:
        raise ValueError("Choose a JPEG or PNG image up to 12 MB.")
    try:
        with Image.open(BytesIO(content), formats=["JPEG", "PNG"]) as source:
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("Choose an image with at most 24 million pixels.")
            if getattr(source, "is_animated", False):
                raise ValueError("Choose a single image frame.")
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("This file could not be opened as a JPEG or PNG image.") from error


def model_pixels(image: Image.Image, size: int) -> np.ndarray:
    # Fit the full field of view and preserve the original aspect ratio.
    fitted = ImageOps.pad(
        image, (size, size), method=Image.Resampling.BILINEAR, color=(0, 0, 0)
    )
    return np.asarray(fitted, dtype=np.uint8)


# ImageNet channel means used by VGG16 preprocessing (BGR order).
_VGG_MEANS = np.array([103.939, 116.779, 123.68], dtype=np.float32)


def resize_square(image: Image.Image, size: int) -> np.ndarray:
    """Direct resize to a square uint8 array (VGG16 training preprocessing)."""
    return np.asarray(image.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def vgg16_preprocess(pixels_uint8: np.ndarray) -> np.ndarray:
    """Keras VGG16 preprocessing: RGB -> BGR, subtract ImageNet means.

    Implemented in NumPy so the app does not need the Keras applications
    module at inference time; identical to
    keras.applications.vgg16.preprocess_input for float inputs.
    """
    batch = np.asarray(pixels_uint8, dtype=np.float32)[..., ::-1]
    return batch - _VGG_MEANS
