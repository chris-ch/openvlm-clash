from pathlib import Path

import numpy as np
import pytest

from chip import ROOT
from picture import PATCHES, colours, loaded

# The memory of the whole encoder on the first scene, written on the PC by python/encoder.py --picture from the processor of the
# model library, and its layout.
CASE = ROOT / "data" / "results" / "encoder-picture"
IMAGE = ROOT / "data" / "images" / "street-1.jpg"


@pytest.mark.skipif(not (CASE.with_suffix(".bin").exists() and IMAGE.exists()), reason="needs make hardware-picture")
def test_the_colours_are_those_of_the_model_library():
    fields = dict(line.split(": ") for line in CASE.with_suffix(".txt").read_text().splitlines()[1:])
    start, end = int(fields["colours"]), int(fields["positions"])
    memory = np.memmap(CASE.with_suffix(".bin"), np.uint8, "r")
    expected = memory[64 * start : 64 * end].reshape(PATCHES, -1)
    assert np.array_equal(colours(loaded(IMAGE)), expected)


def test_a_patch_holds_its_square_of_pixels(tmp_path: Path):
    pixels = np.random.default_rng(0).integers(0, 256, (512, 512, 3), np.uint8)
    from PIL import Image
    found = colours(Image.fromarray(pixels))
    # The third patch: the first of the second group of 2 by 2, top left, so columns 32 to 47 of rows 0 to 15.
    assert np.array_equal(found[4].reshape(3, 16, 16), pixels[0:16, 32:48].transpose(2, 0, 1))
    assert np.array_equal(found[2].reshape(3, 16, 16), pixels[16:32, 0:16].transpose(2, 0, 1))
