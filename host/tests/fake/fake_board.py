"""A stand-in for the real board, for the test of `./openvlm report` without a board (host/tests/fake/report.py).

It answers through the same registers and memory as the board, but instead of computing it gives Python's results: those of the
check's case (data/results/<case>) and those of the street picture (data/expected/street-1), or the same with one fault, chosen by
FAKE_FAULT:

    memory   the memory test finds one wrong beat
    vector   one byte of one image vector is wrong, each time the encoder runs
    layer    one beat of the keys of the language layers is wrong at the end of the check
    word     the eleventh word of the street picture is another one

The chip it answers for is the one that the stand-in for xmutil last loaded (the file FAKE_LOADED). It also checks the colours
that the software writes for the street picture against Python's (colours.bin): if they differ, the image vectors differ too.
Nothing of the chip itself is tested here: only the software and the report.
"""
import mmap
import os
import time
from pathlib import Path

import numpy as np

import chip
import memory_test
from chip import BEAT, CANDIDATE_STRIDE, CONTROL, ENCODER, LANGUAGE, REGISTERS, STATUS, VALID


def fields(path: Path) -> dict[str, int]:
    return {key: int(value) for key, _, value in (line.partition(": ") for line in path.read_text().splitlines()) if value.isdigit()}


class FakeBoard(chip.Board):
    def __init__(self, places: chip.Places, *_, **__) -> None:
        self.places = places
        self.windows = {start: mmap.mmap(-1, bytes_) for start, bytes_ in places.windows()}
        self.registers: dict[int, int] = {}
        self.loaded = Path(os.environ["FAKE_LOADED"]).read_text().strip()
        self.fault = os.environ.get("FAKE_FAULT", "")
        package = Path(os.environ["FAKE_PACKAGE"])
        self.case = package / "data" / "results" / (package / "data" / "results" / "CASE").read_text().strip()
        self.expected = package / "data" / "expected" / "street-1"
        self.case_fields = fields(self.case / "layout.txt")
        self.mode, self.passes, self.answered, self.lists, self.words = None, 0, 0, [], []

    def close(self) -> None:
        for memory in self.windows.values():
            memory.close()

    def get(self, address: int) -> int:
        if address == REGISTERS["identification"]:
            return chip.IDENTIFICATION if self.loaded == "openvlm" else memory_test.IDENTIFICATION
        if address == REGISTERS["version"]:
            return chip.VERSION if self.loaded == "openvlm" else memory_test.VERSION
        return self.registers.get(address, 0)

    def put(self, address: int, value: int) -> None:
        self.registers[address] = value
        if address == REGISTERS["control"] and value:
            (self.chip if self.loaded == "openvlm" else self.memory_test)(value)
            self.registers[REGISTERS["status"]] = 1 << STATUS["finished"]
        elif address == REGISTERS["status"]:
            self.registers[address] = 0

    def wait(self) -> None:
        pass

    def setting(self, stage: str) -> dict[str, int]:
        names = ENCODER if stage == "encoder" else LANGUAGE
        return {name: self.registers.get(REGISTERS[stage] + 4 * i, 0) for i, name in enumerate(names)}

    def memory_test(self, _: int) -> None:
        r = memory_test.REGISTERS
        operation, first, count = (self.registers.get(r[name], 0) for name in ("operation", "first", "count"))
        check = operation == memory_test.OPERATIONS["check"]
        total = 0
        if check and self.registers.get(r["window"]):  # the sum around the border, as the chip reads it
            total = int(np.frombuffer(self.read(first, count), "<u4").sum(dtype=np.uint64)) % 2**32
        time.sleep((count + 100) / memory_test.CLOCK)  # the memory test measures the chip's clock by the processor's
        for name, value in dict(cycles=count + 100, delay=100, beats=count, wrong=int(check and self.fault == "memory"),
                                sum=total).items():
            self.registers[r[name]] = value

    def chip(self, control: int) -> None:
        self.registers[REGISTERS["cycles"]] = 1000
        if control == 1 << CONTROL["encoder"]:
            self.encode(self.setting("encoder"))
        else:
            self.think(self.setting("language"))

    def encode(self, setting: dict[str, int]) -> None:
        if setting["layers"] == self.case_fields["encoder_layers"] and setting["vectors"] == self.case_fields["encoder_vectors"]:
            self.mode, self.passes = "case", 0
            self.lists = [line.split() for line in (self.case / "best.txt").read_text().splitlines()]
            after = np.memmap(self.case / "after.bin", np.uint8, "r").reshape(-1, BEAT)
            start, end = self.case_fields["size"], self.case_fields["total"]
            self.write(start, after[start:end].tobytes())    # what the encoder leaves in its own memory
            vectors = bytearray((self.case / "vectors.bin").read_bytes())
        else:
            self.mode, self.passes, self.answered = "street", 0, 0
            self.words = [int(word) for word in (self.expected / "words.txt").read_text().split()]
            vectors = bytearray((self.expected / "vectors.bin").read_bytes())
            colours = (self.expected / "colours.bin").read_bytes()
            if self.read(setting["colours"], len(colours) // BEAT) != colours:
                vectors[0] ^= 1  # other colours in, other image vectors out
        if self.fault == "vector":
            vectors[7 * 10240 + 100] ^= 0x10
        self.write(setting["vectors"], vectors)

    def think(self, setting: dict[str, int]) -> None:
        self.passes += 1
        lists = []
        if self.mode == "case":
            if self.passes == len((self.case / "passes.txt").read_text().splitlines()):  # the last: the memory as Python leaves it
                after = np.memmap(self.case / "after.bin", np.uint8, "r").reshape(-1, BEAT)
                self.write(0, after[: self.case_fields["size"]].tobytes())
                if self.fault == "layer":
                    keys = self.case_fields["keys"] + 1000
                    self.write(keys, bytes(b ^ 0xFF for b in after[keys].tobytes()))
            if setting["word_count"]:
                for _ in range(setting["count"]):
                    lists.append([(int(w), int(v)) for w, v in self.lists[:20]])
                    del self.lists[:20]
        elif setting["word_count"]:
            k, self.answered = self.answered, self.answered + 1  # the k-th pass that gives words: the k-th word of the answer
            word = self.words[k] if k < len(self.words) else self.stop()
            if self.fault == "word" and k == 10:
                word += 1
            lists = [[(0, 0)]] * (setting["count"] - 1) + [[(word, 0)]]
        for lane, found in enumerate(lists):
            first = REGISTERS["candidates"] + lane * CANDIDATE_STRIDE
            for i in range(chip.CANDIDATES):
                word, value = found[i] if i < len(found) else (0, 0)
                self.registers[first + 8 * i] = word | (1 << VALID) * (i < len(found))
                self.registers[first + 8 * i + 4] = value % 2**32

    def stop(self) -> int:
        from prompt import Text
        return min(Text().stop_words)
