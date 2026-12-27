import numpy as np
import pytest

from chip import BEAT, CANDIDATE_STRIDE, CONTROL, ENCODER, IDENTIFICATION, LANGUAGE, REGISTERS, STATUS, VALID, VERSION, Places
from describe import Describer
from memory import ROW_BEATS, X_BEATS
from prompt import MODEL, Text

pytestmark = pytest.mark.skipif(not (MODEL / "tokenizer.json").exists(), reason="needs the files of Qwen3.5-4B (make setup-qwen35)")
CONTEXT, WORDS = 320, 248320


class ScriptedBoard:
    """Registers and memory of a board whose language decoder answers each pass that reads the word table with the next word of a
    script, in the last position of the pass."""

    def __init__(self, script):
        self.places, self.registers, self.script, self.runs, self.writes = Places(1000, 3000), {}, list(script), [], {}
        self.memory, self.loaded = None, None  # None: a memory just switched on, which holds no model
        self.registers[REGISTERS["identification"]], self.registers[REGISTERS["version"]] = IDENTIFICATION, VERSION

    def put(self, address, value):
        self.registers[address] = value
        if address == REGISTERS["control"]:
            stage = "encoder" if value >> CONTROL["encoder"] & 1 else "language"
            fields = ENCODER if stage == "encoder" else LANGUAGE
            setting = {name: self.registers[REGISTERS[stage] + 4 * i] for i, name in enumerate(fields)}
            self.runs.append((stage, setting))
            if stage == "language" and setting["word_count"]:
                lane = setting["count"] - 1
                at = REGISTERS["candidates"] + lane * CANDIDATE_STRIDE
                self.registers[at], self.registers[at + 4] = 1 << VALID | self.script.pop(0), 1000

    def get(self, address):
        return 1 << STATUS["finished"] if address == REGISTERS["status"] else self.registers.get(address, 0)

    def wait(self):
        pass

    def load(self, beat, path):
        self.loaded = (beat, path)

    def read(self, beat, beats):
        return self.memory[beat : beat + beats].tobytes() if self.memory is not None else b"\xff" * (BEAT * beats)

    def write(self, beat, data):
        self.writes[beat] = np.frombuffer(bytes(data), np.uint8)


@pytest.fixture
def folder(tmp_path):
    """A memory with the layout of a whole model but with nothing in it except the word table's exponent, as a sparse file."""
    hidden, angles = 1000, 1000 + X_BEATS * CONTEXT
    fields = dict(context=CONTEXT, first_layer=0, layers=32, weights=0, hidden=hidden, angles=angles, keys=angles + 4 * CONTEXT)
    fields |= dict(values=fields["keys"] + 10, key_scales=fields["keys"] + 20, value_scales=fields["keys"] + 30, states=fields["keys"] + 40)
    fields |= dict(history=fields["states"] + 516 * 2, words=fields["states"] + 516 * 2 + 100, word_count=WORDS)
    fields["size"] = fields["words"] + 1 + 160 + ROW_BEATS * WORDS
    encoder = {f"encoder_{name}": fields["size"] + 10 * i for i, name in enumerate(ENCODER)} | dict(encoder_patches=1024, encoder_layers=24)
    fields |= encoder | dict(total=encoder["encoder_vectors"] + 1)
    (tmp_path / "layout.txt").write_text("".join(f"{key}: {value}\n" for key, value in fields.items()))
    with open(tmp_path / "model.bin", "wb") as file:
        file.truncate(BEAT * fields["total"])
    return tmp_path, fields


def test_a_picture_goes_through_the_encoder_then_the_prompt_in_fours_then_a_pass_per_word(folder, tmp_path):
    path, fields = folder
    text = Text()
    words = text.tokenizer.encode(" A street", add_special_tokens=False).ids
    board = ScriptedBoard(words + [min(text.stop_words)])
    picture = tmp_path / "picture.png"
    from PIL import Image
    Image.new("RGB", (640, 480), (200, 30, 30)).save(picture)
    found, answer = Describer(board, path, text).describe(picture, "What is this?", 10)
    assert answer == words and found == " A street"

    prompt = text.prompt("What is this?")
    length = len(prompt.words)
    stage, encoder = board.runs[0]
    assert stage == "encoder" and encoder["vectors"] == fields["hidden"] + X_BEATS * prompt.image.start
    passes = [(s["first"], s["count"], s["word_count"]) for h, s in board.runs[1:]]
    expected = [(first, min(4, length - first), WORDS if first + 4 >= length else 0) for first in range(0, length, 4)]
    expected += [(length + i, 1, WORDS) for i in range(len(words))]
    assert passes == expected
    # Each word of the answer is written as x of its position before the pass that reads it.
    for i in range(len(words)):
        assert fields["hidden"] + X_BEATS * (length + i) in board.writes
    assert len(board.writes[fields["angles"]]) == BEAT * 4 * (length + 10)
    assert board.writes[fields["encoder_colours"]].reshape(1024, 768)[:, :256].min() == 200


def test_the_model_is_loaded_only_if_the_memory_does_not_hold_it_already(folder):
    path, _ = folder
    board = ScriptedBoard([])
    assert Describer(board, path, Text()).reloaded and board.loaded == (0, path / "model.bin")
    board = ScriptedBoard([])
    board.memory = np.memmap(path / "model.bin", np.uint8, "r").reshape(-1, BEAT)  # still there since the last picture
    assert not Describer(board, path, Text()).reloaded and board.loaded is None
