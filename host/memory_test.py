"""Check the board's memory through the chip's memory ports, and measure its speed, with the design "memory_test"
(haskell/src/OpenVLM/Board/MemoryTest.hs; its registers in doc/board.md).

    uv run --project host python host/memory_test.py [--random]    on the simulated board (make hardware-memory-test-simulator)
    ... memory_test.py --board                                     on the real board (./openvlm memory-test): overwrites all of the
                                                                   chip's memory, so the next description loads the model again

1. Each window is filled with a pattern and read back, with three seeds: a beat that comes back changed, or from the wrong place,
   is counted.
2. Beats on both sides of the border between the windows, read by the chip as it reads the model, and by this software through
   /dev/mem: the same sum shows that both find each beat in the same place.
3. The speed: one long read, as the weights are read, and reads in short bursts, as K, V, their scales and the states are.
"""
import argparse
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from chip import BEAT, LOWER, REGISTERS as CHIP, STATUS, UPPER, WINDOW, Board, ChipError, Places, SimulatedBoard, verdict

IDENTIFICATION, VERSION = 0x4F564D54, 1  # "OVMT"
# As haskell/src/OpenVLM/Board/RegisterMap.hs (TestRegister); a test checks that they agree.
REGISTERS = dict(identification=0x000, version=0x004, control=0x008, status=0x00C, image=0x010, cycles=0x014, beats=0x018,
                 window=0x020, upper=0x024, operation=0x040, first=0x044, count=0x048, length=0x04C, stride=0x050, seed=0x054,
                 delay=0x058, wrong=0x05C, sum=0x060, waiting=0x070)
OPERATIONS = dict(fill=0, check=1)
CLOCK = 166.665e6  # of the chip in the bitstream
PEAK = 19.2e9      # bytes per second of the KR260's memory
SHORT = (16, 4, 1)  # beats in each burst of the short reads
assert (CHIP["status"], CHIP["control"]) == (REGISTERS["status"], REGISTERS["control"])  # Board.wait reads the chip's status


@dataclass(frozen=True)
class Result:
    cycles: int
    delay: int
    beats: int
    wrong: int
    sum: int
    waiting: tuple


class MemoryTest:
    def __init__(self, board) -> None:
        self.board = board
        found = board.get(REGISTERS["identification"]), board.get(REGISTERS["version"])
        if found != (IDENTIFICATION, VERSION):
            raise ChipError(f"not the memory test: identification {found[0]:#x}, version {found[1]}")

    def windows(self, lower: int, upper: int = 0, border: int = 0) -> None:
        """Where the beats are, as for the chip; with border 0, all of them from `lower` on."""
        for name, value in dict(image=lower // 4096, upper=upper // 4096, window=border).items():
            self.board.put(REGISTERS[name], value)

    def run(self, operation: str, first: int, count: int, length: int = 64, stride: int = 64, seed: int = 0) -> Result:
        for name, value in dict(operation=OPERATIONS[operation], first=first, count=count, length=length, stride=stride,
                                seed=seed).items():
            self.board.put(REGISTERS[name], value)
        self.board.put(REGISTERS["control"], 1)
        self.board.wait()
        status = self.board.get(REGISTERS["status"])
        self.board.put(REGISTERS["status"], 1 << STATUS["finished"])
        if status != 1 << STATUS["finished"]:
            errors = [name for name in ("read_error", "write_error", "busy") if status >> STATUS[name] & 1]
            raise ChipError(f"status {status:#x}: {', '.join(errors) or 'not finished'}")
        return Result(*(self.board.get(REGISTERS[name]) for name in ("cycles", "delay", "beats", "wrong", "sum")),
                      waiting=tuple(self.board.get(REGISTERS["waiting"] + 4 * port) for port in range(4)))


def wrong_beats(test: MemoryTest, start: int, size: int, seed: int) -> int:
    """Fill a whole window before reading it back, so that a beat that lands in the wrong place is noticed."""
    test.windows(start)
    test.run("fill", 0, size // BEAT, seed=seed)
    return test.run("check", 0, size // BEAT, seed=seed).wrong


def border_agrees(test: MemoryTest, board, places: Places, beats: int) -> bool:
    """The chip's sum of the beats around the border, read as it reads the model, against this software's."""
    first = places.border - beats // 2
    test.windows(places.lower, places.upper, places.border)
    found = test.run("check", first, beats).sum
    expected = int(np.frombuffer(board.read(first, beats), "<u4").sum(dtype=np.uint64)) % 2**32
    return found == expected


def speed(name: str, result: Result, clock: float) -> float:
    rate = result.beats / result.cycles
    print(f"{name:26} {rate:6.1%} of the cycles bring a beat, {rate * BEAT * clock / 1e9:5.2f} GB/s, {rate * BEAT * clock / PEAK:4.0%} "
          f"of the peak; first beat after {result.delay} cycles; the ports waited "
          f"{', '.join(f'{w / result.cycles:.1%}' for w in result.waiting)}", flush=True)
    return rate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--board", action="store_true", help="the real board instead of the simulation")
    parser.add_argument("--megabytes", type=int, help="of each window to check (default: all on the board, 2 in the simulation)")
    parser.add_argument("--random", action="store_true", help="simulate a memory that pauses and answers late")
    parser.add_argument("--summary", type=Path, help="add the verdict of the memory to this file")
    args = parser.parse_args()
    sizes = (WINDOW, WINDOW - LOWER) if args.board else (2**21, 2**21)  # upper, lower
    if args.megabytes:
        sizes = tuple(min(size, args.megabytes * 2**20) for size in sizes)
    places = Places(sizes[0] // BEAT, sum(sizes) // BEAT)
    board, wrong, agrees = None, 0, False
    try:
        board = Board(places) if args.board else SimulatedBoard(places, args.random, design="memory_test")
        test = MemoryTest(board)
        upper = places.border
        clock = CLOCK
        if args.board:
            began = time.monotonic()
            test.windows(UPPER)
            cycles = test.run("check", 0, upper).cycles
            clock = cycles / (time.monotonic() - began)
            print(f"the chip's clock runs at about {clock / 1e6:.0f} MHz (by the processor's clock, to about 2%)", flush=True)
            if abs(clock / CLOCK - 1) > 0.05:
                raise ChipError(f"the clock should run at {CLOCK / 1e6:.1f} MHz")

        for seed in (random.getrandbits(32), 0, 0xFFFFFFFF):
            for k, (name, start, size) in enumerate((("upper", UPPER, sizes[0]), ("lower", LOWER, sizes[1]))):
                found = wrong_beats(test, start, size, seed ^ 0x5A5A5A5A * k)
                wrong += found
                print(f"{name} window, {size // 2**20} MB filled and read back, seed {seed ^ 0x5A5A5A5A * k:#010x}: {found} of "
                      f"{size // BEAT} beats wrong", flush=True)

        around = min(2**20, 2 * min(places.border, places.total - places.border))
        agrees = border_agrees(test, board, places, around)
        print(f"{around} beats around the border between the windows: the chip and this software "
              f"{'find the same' if agrees else 'DO NOT find the same'}", flush=True)

        test.windows(UPPER)
        rate = speed("one long read:", test.run("check", 0, min(upper, 2**24)), clock)
        for length in SHORT:
            speed(f"bursts of {length} beat{'s' * (length > 1)}:", test.run("check", 0, min(upper, 2**20), length, length), clock)
        print(f"RESULT {wrong} wrong beats; the border {'agrees' if agrees else 'DISAGREES'}; long reads bring a beat in {rate:.1%} "
              "of the cycles (the simulated board assumes 100%)", flush=True)
    except (ChipError, OSError) as error:
        sys.exit(f"error: {error}")
    finally:
        if board:
            board.close()
    verdict(args.summary, "memory", wrong == 0 and agrees)
    sys.exit(0 if wrong == 0 and agrees else 1)


if __name__ == "__main__":
    main()
