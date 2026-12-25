"""The chip as the software on the ARM processor sees it: registers, memory, and the two halves. The addresses are those of
haskell/src/OpenVLM/Board/RegisterMap.hs (a test checks that they agree) and are described in doc/board.md.

Memory is counted in beats of 64 bytes from the start of the chip's area; the physical address of that start goes into the Image
register, divided by 4,096.
"""
import mmap
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BEAT = 64
IDENTIFICATION, VERSION = 0x4F564C4D, 1  # "OVLM"
REGISTERS = dict(identification=0x000, version=0x004, control=0x008, status=0x00C, image=0x010, cycles=0x014, beats=0x018,
                 progress=0x01C, encoder=0x040, language=0x080, candidates=0x100)
CONTROL = dict(encoder=0, language=1)
STATUS = dict(busy=0, finished=1, read_error=2, write_error=3, encoder_busy=4, language_busy=5)
CANDIDATES, CANDIDATE_STRIDE, VALID = 20, 256, 31
FRACTION = 256  # values of the best words have 8 fraction bits
# The fields of each setting, in the order of Encoder.Start and Language.Start, one register each.
ENCODER = ("patches", "layers", "weights", "ends", "colours", "positions", "hidden", "angles", "queries", "keys", "values",
           "key_scales", "value_scales", "vectors")
LANGUAGE = ("first", "count", "first_layer", "layers", "context", "weights", "hidden", "angles", "keys", "values", "key_scales",
            "value_scales", "states", "history", "words", "word_count")
REGISTER_ADDRESS = 0xA000_0000  # as in openllm-clash's block design
MEMORY_ADDRESS = 0x8_0000_0000  # the upper 2 GB of the board's memory, as in openllm-clash; more if Linux leaves it alone
PATIENCE = 120  # seconds for one run of a half on the board
PART = 2**22  # bytes copied at once into the board's memory


class ChipError(Exception):
    pass


@dataclass(frozen=True)
class Candidate:
    word: int   # row of the word table
    value: int  # times FRACTION


class SimulatedBoard:
    """The board in Verilator (tools/board-simulator.cpp, after `make hardware-board-simulator`). Files given to load and save must
    be inside the repository, which the simulator's container sees at the same path."""

    def __init__(self, size: int, random: bool = False, address: int = MEMORY_ADDRESS) -> None:
        self.address = address
        arguments = [str(size), str(address)] + ["random"] * random
        self.process = subprocess.Popen([ROOT / "tools" / "simulator.sh", "board", "run", *arguments], text=True, bufsize=1,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def reply(self, command: str, kind: str) -> list[str]:
        try:
            self.process.stdin.write(command + "\n")
        except BrokenPipeError:
            raise ChipError("the simulation has stopped") from None
        answer = self.process.stdout.readline().split()
        if not answer or answer[0] != kind:
            raise ChipError("simulation: " + (" ".join(answer) or "no answer"))
        return answer[1:]

    def put(self, address: int, value: int) -> None:
        self.reply(f"put {address} {value}", "ok")

    def get(self, address: int) -> int:
        return int(self.reply(f"get {address}", "value")[0])

    def wait(self) -> None:
        self.reply("wait", "finished")

    def load(self, beat: int, path: Path) -> None:
        self.reply(f"load {beat} {Path(path).resolve()}", "ok")

    def save(self, beat: int, beats: int, path: Path) -> None:
        self.reply(f"save {beat} {beats} {Path(path).resolve()}", "ok")

    def write(self, beat: int, data) -> None:
        """Bytes into the memory from this beat on, through a file that the simulator's container can see."""
        path = ROOT / "temp" / "host" / "written.bin"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(data))
        self.load(beat, path)

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait()


class Board:
    """The registers and the memory of the real board, through /dev/mem. Needs root, and memory that Linux leaves alone."""

    def __init__(self, size: int, path: str = "/dev/mem", registers: int = REGISTER_ADDRESS, address: int = MEMORY_ADDRESS) -> None:
        import ctypes
        self.address = address
        file = os.open(path, os.O_RDWR | os.O_SYNC)
        try:
            self.page = mmap.mmap(file, mmap.PAGESIZE, offset=registers)
            self.memory = mmap.mmap(file, size, offset=address)
        finally:
            os.close(file)
        # Exactly one access of 32 bits each time, which slices of the mmap would not guarantee.
        self.words = (ctypes.c_uint32 * (mmap.PAGESIZE // 4)).from_buffer(self.page)

    def put(self, address: int, value: int) -> None:
        self.words[address // 4] = value

    def get(self, address: int) -> int:
        return self.words[address // 4]

    def wait(self) -> None:
        end = time.monotonic() + PATIENCE
        while not self.get(REGISTERS["status"]) >> STATUS["finished"] & 1:
            if time.monotonic() > end:
                raise ChipError("the hardware does not finish")
            time.sleep(0.001)

    def load(self, beat: int, path: Path) -> None:
        """Part after part, because the model is larger than what Linux keeps for itself."""
        with open(path, "rb") as file:
            at = BEAT * beat
            while part := file.read(PART):
                self.memory[at : at + len(part)] = part
                at += len(part)

    def save(self, beat: int, beats: int, path: Path) -> None:
        Path(path).write_bytes(self.memory[BEAT * beat : BEAT * (beat + beats)])

    def write(self, beat: int, data) -> None:
        data = bytes(data)
        self.memory[BEAT * beat : BEAT * beat + len(data)] = data

    def close(self) -> None:
        del self.words
        self.page.close()
        self.memory.close()


class Chip:
    """Both halves of the chip, one run at a time."""

    def __init__(self, board) -> None:
        self.board = board
        found = board.get(REGISTERS["identification"]), board.get(REGISTERS["version"])
        if found != (IDENTIFICATION, VERSION):
            raise ChipError(f"not the expected hardware: identification {found[0]:#x}, version {found[1]}")
        board.put(REGISTERS["image"], board.address // 4096)
        self.cycles = 0        # of the last run
        self.total_cycles = 0

    def setting(self, half: str, values: dict[str, int]) -> None:
        fields = ENCODER if half == "encoder" else LANGUAGE
        assert set(values) == set(fields), set(values) ^ set(fields)
        for i, name in enumerate(fields):
            self.board.put(REGISTERS[half] + 4 * i, values[name])

    def run(self, half: str) -> None:
        """Start one half with the setting written last, and wait until it is done."""
        self.board.put(REGISTERS["control"], 1 << CONTROL[half])
        self.board.wait()
        status = self.board.get(REGISTERS["status"])
        self.board.put(REGISTERS["status"], 1 << STATUS["finished"])
        if status != 1 << STATUS["finished"]:
            errors = [name for name in ("read_error", "write_error", "busy") if status >> STATUS[name] & 1]
            raise ChipError(f"status {status:#x}: {', '.join(errors) or 'not finished'}")
        self.cycles = self.board.get(REGISTERS["cycles"])
        self.total_cycles += self.cycles

    def encode(self, setting: dict[str, int]) -> None:
        self.setting("encoder", setting)
        self.run("encoder")

    def think(self, setting: dict[str, int]) -> list[list[Candidate]]:
        """One pass of the language part. With rows of the word table, the 20 best words of each position of the pass, best first."""
        self.setting("language", setting)
        self.run("language")
        return [self.best(lane) for lane in range(setting["count"])] if setting["word_count"] else []

    def best(self, lane: int) -> list[Candidate]:
        first = REGISTERS["candidates"] + lane * CANDIDATE_STRIDE
        found = []
        for i in range(CANDIDATES):
            word, value = self.board.get(first + 8 * i), self.board.get(first + 8 * i + 4)
            if word >> VALID & 1:
                found.append(Candidate(word & (1 << VALID) - 1, value - (value >> 31 << 32)))
        return found
