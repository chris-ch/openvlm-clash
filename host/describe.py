"""A picture in, a description out: the software on the ARM processor of the KR260.

    uv run --project host python host/describe.py PICTURE [--question TEXT] [--json] [--words N] [--board]

The memory of the chip comes from a folder with layout.txt and the memory before the first picture (model.bin, or before.bin of
python/language_memory.py): the weights of both stages and the word table. For each picture the software writes the colours, the
vectors of the words of the prompt and the angles of every position, and empties the state; the encoder then writes the image
vectors into x, the language decoder reads the prompt in passes of four positions, and each word of the answer takes one more pass.
The next word is always the best of the 20 that the chip gives, as the 50 scenes were described. Without --board, the board is
simulated (make hardware-board-simulator): a whole picture then takes many hours.

With --expected FOLDER (data/expected/street-1 in the package, from make board-expected) the board's results are compared with
Python's for this picture: the image vectors after the encoder (vectors.bin) and the words (words.txt). If the image vectors differ,
Python's are written in their place, so that the words show whether the language layers are right on their own.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from chip import BEAT, ENCODER, LANGUAGE, Board, Chip, ChipError, Places, SimulatedBoard, verdict
from memory import ANGLE_BEATS, X_BEATS, Words, angles, beats, empty_states, layout
from picture import colours, loaded
from prompt import Text

CLOCK = 166.665e6  # of the chip on the board
PASS = 4           # positions at most in one pass
QUESTION = "Describe this image in two or three sentences. Mention only what you can clearly see."
MEMORY = Path(__file__).resolve().parent.parent / "data" / "board"  # make board-memory


class Describer:
    def __init__(self, board, folder: Path, text: Text) -> None:
        self.board, self.text, self.fields = board, text, layout(folder / "layout.txt")
        image = folder / "model.bin" if (folder / "model.bin").exists() else folder / "before.bin"
        if image.stat().st_size != BEAT * self.fields["total"]:
            raise ChipError(f"{image} does not have the size of its layout")
        self.words = Words(np.memmap(image, np.uint8, "r").reshape(-1, BEAT), self.fields)
        self.chip = Chip(board)
        self.reloaded = not self.holds_model(image)
        if self.reloaded:
            board.load(0, image)

    def holds_model(self, image: Path) -> bool:
        """Whether the board's memory still holds this model, which it does until the board is switched off: then the 2.5 GB need
        not come from the SD card again. Compared at places that neither the chip nor this software ever writes: the weights of
        the language layers, the word table and the encoder's weights, 4 KiB at each of 17 places."""
        f, file = self.fields, np.memmap(image, np.uint8, "r").reshape(-1, BEAT)
        regions = [(f["weights"], f["hidden"]), (f["words"], f["size"])]
        places = [start + (end - start - 64) * i // 7 for start, end in regions for i in range(8)]
        if "encoder_weights" in f:
            places.append(f["encoder_weights"])
        return all(self.board.read(p, 64) == file[p : p + 64].tobytes() for p in places)

    def setting(self, first: int, count: int, words: bool) -> dict[str, int]:
        fields = {name: self.fields[name] for name in LANGUAGE if name in self.fields}
        return {**fields, "first": first, "count": count, "word_count": self.fields["word_count"] if words else 0}

    def prepare(self, picture: Path, question: str, limit: int):
        """Write what this picture and this question need into the memory."""
        f, board = self.fields, self.board
        prompt = self.text.prompt(question)
        end = len(prompt.words) + limit
        if end > f["context"]:
            raise ValueError(f"the prompt ({len(prompt.words)} positions) and {limit} words do not fit into {f['context']} positions")
        x = np.zeros((len(prompt.words) * X_BEATS, BEAT), np.uint8)
        for p, word in enumerate(prompt.words):
            if p not in prompt.image:   # where the image vectors go, x is 0 until the encoder writes them
                x[p * X_BEATS : (p + 1) * X_BEATS] = beats(self.words.vector(word))
        board.write(f["hidden"], x)
        board.write(f["angles"], np.concatenate([beats(angles(prompt.place(p))) for p in range(end)]))
        board.write(f["keys"], np.zeros((f["states"] - f["keys"], BEAT), np.uint8))
        board.write(f["states"], empty_states(f))
        board.write(f["history"], np.zeros((f["words"] - f["history"], BEAT), np.uint8))
        board.write(f["encoder_colours"], colours(loaded(picture)))
        return prompt

    def describe(self, picture: Path, question: str, limit: int, written=lambda piece: None, vectors: bytes | None = None,
                 judged=lambda same: None) -> tuple[str, list[int]]:
        """With `vectors`, Python's image vectors: compared with the encoder's, which they replace if they differ; `judged` gets
        whether they are the same."""
        prompt = self.prepare(picture, question, limit)
        setting = {name: self.fields["encoder_" + name] for name in ENCODER}
        place = self.fields["hidden"] + X_BEATS * prompt.image.start
        self.chip.encode({**setting, "vectors": place})
        if vectors is not None:
            found = np.frombuffer(self.board.read(place, len(vectors) // BEAT), np.uint8).reshape(-1, X_BEATS * BEAT)
            wrong = np.flatnonzero((found != np.frombuffer(vectors, np.uint8).reshape(found.shape)).any(1))
            judged(not len(wrong))
            if len(wrong):
                print(f"encoder: {len(wrong)} of {len(found)} image vectors differ from Python's, the first is {wrong[0]}; "
                      "the language layers go on with Python's", file=sys.stderr, flush=True)
                self.board.write(place, vectors)
            else:
                print(f"encoder: {self.chip.cycles:,} cycles; image vectors the same as Python's", file=sys.stderr, flush=True)
        length = len(prompt.words)
        for first in range(0, length, PASS):
            count = min(PASS, length - first)
            best = self.chip.think(self.setting(first, count, first + count == length))
        stream, answer, text = self.text.stream(), [], ""
        for position in range(length, length + limit):
            word = best[-1][0].word
            if word in self.text.stop_words:
                break
            answer.append(word)
            piece = stream(word)
            text += piece
            written(piece)
            self.board.write(self.fields["hidden"] + X_BEATS * position, beats(self.words.vector(word)))
            best = self.chip.think(self.setting(position, 1, True))
        return text, answer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("picture", type=Path)
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument("--json", action="store_true", help="the answer and its times as one line of JSON")
    parser.add_argument("--words", type=int, default=120, help="most words of the answer")
    parser.add_argument("--memory", type=Path, default=MEMORY, help="folder with layout.txt and the memory before the first picture")
    parser.add_argument("--board", action="store_true", help="the real board instead of the simulation")
    parser.add_argument("--expected", type=Path, help="folder with Python's image vectors and words for this picture, to compare")
    parser.add_argument("--summary", type=Path, help="with --expected: add the verdicts of the encoder and the words to this file")
    arguments = parser.parse_args()
    fields = layout(arguments.memory / "layout.txt")
    places = Places.of(fields)
    vectors, words = None, None
    if arguments.expected:
        vectors = (arguments.expected / "vectors.bin").read_bytes()
        words = [int(line) for line in (arguments.expected / "words.txt").read_text().split()]
    board, describer, judged = None, None, []
    began = time.monotonic()
    try:
        board = Board(places) if arguments.board else SimulatedBoard(places)
        describer = Describer(board, arguments.memory, Text())
        show = (lambda piece: None) if arguments.json else (lambda piece: print(piece, end="", flush=True))
        text, answer = describer.describe(arguments.picture, arguments.question, arguments.words, show, vectors,
                                          lambda same: (judged.append(same), verdict(arguments.summary, "encoder", same)))
    except (ChipError, OSError, ValueError) as error:
        sys.exit(f"error: {error}")
    finally:
        if board is not None:
            board.close()
    if words is not None:
        verdict(arguments.summary, "words", answer == words)
        first = next((n for n, (a, b) in enumerate(zip(answer, words)) if a != b), min(len(answer), len(words)))
        print("\nwords: " + (f"the same as Python's, all {len(words)}" if answer == words else
                             f"differ from Python's from word {first + 1} on ({len(answer)} words here, {len(words)} in Python)"),
              file=sys.stderr, flush=True)
    seconds = describer.chip.total_cycles / CLOCK
    if arguments.json:
        print(json.dumps(dict(picture=str(arguments.picture), description=text.strip(), words=answer, chip_seconds=round(seconds, 2))))
    else:
        print(f"\n[{len(answer)} words; the chip at {CLOCK / 1e6:.1f} MHz: {seconds:.1f} s; here {time.monotonic() - began:.0f} s]",
              file=sys.stderr)
    sys.exit(0 if words is None or (answer == words and all(judged)) else 1)


if __name__ == "__main__":
    main()
