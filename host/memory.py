"""What the software writes into the chip's memory for each picture, next to the weights that stay there: the vector of every word of
the prompt (x), the angles of every position, the colours of the picture, and an empty state. The places of all parts are those of
the layout that came with the weights (layout.txt, from python/language_memory.py); the rules are those of python/language.py.

Numbers are little-endian, element 0 first; memory is counted in beats of 64 bytes.
"""
from pathlib import Path

import numpy as np

from chip import BEAT

WIDTH = 2560            # values of x
X_BEATS = WIDTH * 4 // BEAT   # 160
GROUP = 32              # values of a row of the word table with one scale
ROW_BEATS = 2 + WIDTH // 2 // BEAT  # scales and bias, then 4 bits per value: 22
ROTATED = 64            # values of a head that are rotated
ANGLE_BEATS = 4
LINEAR_HEADS, STATE_BEATS, EXPONENT_MAX = 32, 516, 47   # a state table: 512 beats of values, 4 of exponents and lengths


def layout(path: Path) -> dict[str, int]:
    fields = {}
    for line in Path(path).read_text().splitlines():
        key, _, value = line.partition(": ")
        if value.isdigit():
            fields[key] = int(value)
    fields.setdefault("total", fields["size"])
    return fields


def shift(x: np.ndarray, bits: int) -> np.ndarray:
    """x / 2**bits, rounded half up; negative bits shift left. As integer.shift of openllm-clash."""
    return (x + (1 << bits - 1)) >> bits if bits > 0 else x << -bits


class Words:
    """The word table in the memory image: the vector of a word from its 4-bit row, as Language.embed."""

    def __init__(self, image: np.ndarray, fields: dict[str, int]) -> None:
        start = fields["words"]
        self.exponent = int(image[start, 0].view(np.int8))
        self.rows = image[start + 1 + X_BEATS : start + 1 + X_BEATS + ROW_BEATS * fields["word_count"]].reshape(-1, ROW_BEATS * BEAT)

    def vector(self, word: int) -> np.ndarray:
        row = self.rows[word]
        scales = row[: WIDTH // GROUP].astype(np.int64)
        packed = row[2 * BEAT :]
        values = np.empty(WIDTH, np.int64)
        values[0::2], values[1::2] = packed & 15, packed >> 4
        values -= (values & 8) << 1                                  # 4 bits with a sign
        return shift(values * np.repeat(scales, GROUP), -self.exponent - 16)


def angles(place: tuple[int, int, int]) -> np.ndarray:
    """cos and sin in S2.14 of the 32 angles of one position, as Language.rotation, in the order of the memory: cos and sin of angle
    2j, then of 2j + 1. Angle j follows the time if j % 3 is 0, the row if 1, the column if 2."""
    speed = 1e7 ** (-np.arange(0, ROTATED, 2, dtype=np.float64) / ROTATED)
    angle = np.array([place[j % 3] for j in range(ROTATED // 2)], np.float64) * speed
    cos, sin = (np.floor(f(angle) * 2**14 + 0.5).astype(np.int64) for f in (np.cos, np.sin))
    return np.stack((cos[0::2], sin[0::2], cos[1::2], sin[1::2]), -1).ravel()


def beats(values: np.ndarray, kind: str = "<i4") -> np.ndarray:
    data = np.ascontiguousarray(values.astype(kind)).view(np.uint8).ravel()
    return np.concatenate((data, np.zeros(-len(data) % BEAT, np.uint8))).reshape(-1, BEAT)


def empty_states(fields: dict[str, int]) -> np.ndarray:
    """The state of every head of every linear layer, before the first word: values 0, every row empty."""
    tables = (fields["history"] - fields["states"]) // STATE_BEATS
    table = np.zeros((STATE_BEATS, BEAT), np.uint8)
    table[512:] = beats(np.full(128, EXPONENT_MAX), "<u2")
    return np.tile(table, (tables, 1))
