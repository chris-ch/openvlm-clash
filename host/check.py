"""Run one case of python/language_memory.py on the whole board, through its registers as the software would, and compare with
Python: the image vectors that the encoder writes, the 20 best words of every pass that asks for them, and the memory at the end.
If the image vectors differ, Python's are written in their place, so that the language layers are judged on their own.

    uv run --project host python host/check.py data/results/language-memory-picture-1-264-0

The folder holds layout.txt, before.bin, passes.txt, best.txt and after.bin, and for a picture also vectors.bin. Without --board, the
board is simulated (make hardware-board-simulator first), or with --netlist the netlist after synthesis (make check-netlist).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from chip import BEAT, ENCODER, LANGUAGE, Board, Chip, ChipError, Places, SimulatedBoard, verdict

# The parts of the language decoder's memory, in order, as layout.txt names their starts.
PARTS = ("weights", "hidden", "angles", "keys", "states", "history", "words", "size")  # after "size": the encoder's memory


def layout(folder: Path) -> dict[str, int]:
    fields = {}
    for line in (folder / "layout.txt").read_text().splitlines():
        key, _, value = line.partition(": ")
        if value.isdigit():
            fields[key] = int(value)
    fields.setdefault("total", fields["size"])
    return fields


def encoder_setting(fields: dict[str, int]) -> dict[str, int]:
    return {name: fields["encoder_" + name] for name in ENCODER}


def language_setting(fields: dict[str, int], first: int, count: int, words: bool) -> dict[str, int]:
    setting = {name: fields[name] for name in LANGUAGE if name in fields}
    return {**setting, "first": first, "count": count, "word_count": fields["word_count"] if words else 0}


def best_lists(path: Path) -> list[list[tuple[int, int]]]:
    pairs = [tuple(map(int, line.split())) for line in path.read_text().splitlines()]
    return [pairs[i:i + 20] for i in range(0, len(pairs), 20)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--board", action="store_true", help="the real board instead of the simulation")
    parser.add_argument("--random", action="store_true", help="a simulated memory that pauses and answers late at random")
    parser.add_argument("--seed", type=int, help="with --random: the seed of the pauses (the simulator's own, 12345, by default)")
    parser.add_argument("--netlist", action="store_true", help="the board as Vivado synthesised it (make check-netlist), far slower")
    parser.add_argument("--summary", type=Path, help="add the verdicts of the encoder and the language layers to this file")
    arguments = parser.parse_args()
    folder = arguments.folder.resolve()
    fields = layout(folder)
    passes = [tuple(map(int, line.split())) for line in (folder / "passes.txt").read_text().splitlines()]
    wanted = best_lists(folder / "best.txt")
    places = Places.of(fields)
    board, chip, encoder, language = None, None, True, True
    began = time.monotonic()
    try:
        board = Board(places) if arguments.board else SimulatedBoard(places, arguments.random, "netlist" if arguments.netlist else "board",
                                                                           arguments.seed)
        chip = Chip(board)
        board.load(0, folder / "before.bin")
        if "encoder_patches" in fields:
            chip.encode(encoder_setting(fields))
            found = folder / f"found-vectors-{os.getpid()}.bin"  # each run its own, so that runs can go side by side
            vectors = (folder / "vectors.bin").read_bytes()
            board.save(fields["encoder_vectors"], len(vectors) // BEAT, found)
            encoder = found.read_bytes() == vectors
            if encoder:
                found.unlink()
            print(f"encoder: {chip.cycles:,} cycles; image vectors {'the same as' if encoder else 'differ from'} Python's", flush=True)
            if not encoder:
                board.write(fields["encoder_vectors"], vectors)
                print("the language layers go on with Python's image vectors", flush=True)
        for n, (first, count, words) in enumerate(passes):
            lists = chip.think(language_setting(fields, first, count, bool(words)))
            line = f"pass {n + 1} of {len(passes)}, positions {first} to {first + count - 1}: {chip.cycles:,} cycles"
            for lane, found in enumerate(lists):
                expected = wanted.pop(0)
                here = [(c.word, c.value) for c in found] == expected
                language &= here
                line += f"; position {first + lane}: word {found[0].word if found else None}" + ("" if here else ", the best words differ")
            print(line, flush=True)
        found = folder / f"found-{os.getpid()}.bin"
        board.save(0, fields["total"], found)
        memory, expected = (np.fromfile(path, np.uint8).reshape(-1, BEAT) for path in (found, folder / "after.bin"))
        for name, start, end in zip(PARTS, (fields[p] for p in PARTS), [fields[p] for p in PARTS[1:]] + [fields["total"]]):
            wrong = np.flatnonzero((memory[start:end] != expected[start:end]).any(1))
            if len(wrong):
                if name == "size":
                    encoder = False
                else:
                    language = False
                print(f"{'the encoder' if name == 'size' else name}: {len(wrong)} beats differ, the first at {start + wrong[0]}", flush=True)
        if encoder and language:
            found.unlink()
    except (ChipError, OSError) as error:
        sys.exit(f"error: {error}")
    finally:
        if board is not None:
            board.close()
    if "encoder_patches" in fields:
        verdict(arguments.summary, "encoder", encoder)
    verdict(arguments.summary, "language", language)
    same = encoder and language
    print(f"{chip.total_cycles:,} cycles in {time.monotonic() - began:.0f} s; "
          + ("memory and words are the same as Python's" if same else "something differs"))
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
