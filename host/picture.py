"""A picture as the encoder takes it: made 512 by 512 pixels, cut into 1,024 patches of 16 by 16, and each patch as its 768 colour
values (red, green, blue, each row by row), in the order of the model library's processor: 2 by 2 patches together, those groups
row by row. The values are the bytes of the picture, 0 to 255; the chip subtracts 128 and scales them itself.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from prompt import MERGE, SIDE

PATCH = 16
PATCHES = (SIDE // PATCH) ** 2


def loaded(path: Path) -> Image.Image:
    """As the PC did for the 50 scenes: turned as the photo says, in red, green and blue, resized with the bicubic filter."""
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return image.resize((SIDE, SIDE), Image.Resampling.BICUBIC)


def colours(image: Image.Image) -> np.ndarray:
    """1,024 patches of 768 bytes."""
    pixels = np.asarray(image, np.uint8).transpose(2, 0, 1)          # colour, row, column
    side = SIDE // PATCH // MERGE
    parts = pixels.reshape(3, side, MERGE, PATCH, side, MERGE, PATCH)  # colour, group row, row in group, pixel row, ...
    return np.ascontiguousarray(parts.transpose(1, 4, 2, 5, 0, 3, 6)).reshape(PATCHES, 3 * PATCH * PATCH)
