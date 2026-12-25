import json
from pathlib import Path

import numpy as np
import pytest

from chip import BEAT, ROOT
from memory import ANGLE_BEATS, X_BEATS, Words, angles, beats, empty_states, layout
from picture import colours, loaded

# The memory before the first scene, as python/language_memory.py --scene 0 --picture wrote it on the PC: all layers of both halves,
# the whole word table, x of the prompt and of four words of the answer, their angles, and the colours of the picture.
CASE = ROOT / "data" / "results" / "language-memory-picture"
SCENE = json.loads((Path(__file__).parent / "scenes.json").read_text())[0]
IMAGE_WORD = 248056

pytestmark = pytest.mark.skipif(not (CASE / "before.bin").exists(), reason="needs make chip35-language-memory ARGS=\"--scene 0 --picture\"")


@pytest.fixture(scope="module")
def case():
    fields = layout(CASE / "layout.txt")
    return fields, np.memmap(CASE / "before.bin", np.uint8, "r").reshape(-1, BEAT)


def test_the_vectors_of_the_words_are_those_of_the_pc(case):
    fields, image = case
    words, positions = Words(image, fields), fields["positions"]
    all_words = SCENE["words"] + SCENE["answer"]
    for p in range(positions):
        found = image[fields["hidden"] + X_BEATS * p : fields["hidden"] + X_BEATS * (p + 1)]
        expected = np.zeros((X_BEATS, BEAT), np.uint8) if all_words[p] == IMAGE_WORD else beats(words.vector(all_words[p]))
        assert np.array_equal(found, expected), p


def test_the_angles_are_those_of_the_pc(case):
    fields, image = case
    for p in range(fields["positions"]):
        found = image[fields["angles"] + ANGLE_BEATS * p : fields["angles"] + ANGLE_BEATS * (p + 1)]
        assert np.array_equal(found, beats(angles(tuple(SCENE["places"][p])))), p


def test_the_state_starts_empty_and_the_colours_are_the_picture(case):
    fields, image = case
    assert np.array_equal(image[fields["states"] : fields["history"]], empty_states(fields))
    assert not image[fields["history"] : fields["words"]].any() and not image[fields["keys"] : fields["states"]].any()
    found = image[fields["encoder_colours"] : fields["encoder_positions"]].reshape(1024, -1)
    assert np.array_equal(found, colours(loaded(ROOT / "data" / "images" / "street-1.jpg")))


BOARD = ROOT / "data" / "board"


@pytest.mark.skipif(not (BOARD / "model.bin").exists(), reason="needs make board-memory")
def test_the_memory_of_the_board_holds_what_the_scene_held(case):
    """The same weights, word table, encoder weights, learned positions and angles of the patches, wherever the layout puts them;
    nothing that belongs to one picture."""
    fields, scene = case
    board_fields = layout(BOARD / "layout.txt")
    board = np.memmap(BOARD / "model.bin", np.uint8, "r").reshape(-1, BEAT)
    assert len(board) == board_fields["total"]
    for name, end in (("weights", "hidden"), ("words", "size"), ("encoder_weights", "encoder_colours"),
                      ("encoder_positions", "encoder_hidden"), ("encoder_angles", "encoder_queries")):
        assert board_fields[end] - board_fields[name] == fields[end] - fields[name], name
        assert np.array_equal(board[board_fields[name] : board_fields[end]], scene[fields[name] : fields[end]]), name
    assert np.array_equal(board[board_fields["states"] : board_fields["history"]], empty_states(board_fields))
    for name, end in (("hidden", "states"), ("history", "words"), ("encoder_colours", "encoder_positions"),
                      ("encoder_hidden", "encoder_angles"), ("encoder_queries", "total")):
        assert not board[board_fields[name] : board_fields[end]].any(), name
