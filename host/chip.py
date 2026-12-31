"""The chip as the software on the ARM processor sees it: registers, memory, and the two stages. The addresses are those of
haskell/src/OpenVLM/Board/RegisterMap.hs (a test checks that they agree) and are described in doc/board.md.

Memory is counted in beats of 64 bytes, as the chip counts it. The board's memory is two windows of 2 GB that are not next to each
other, so the chip's beats are in two places (`Places`): the language layers' weights, the first beats, in the upper window, and
the rest in the lower window. The Upper and Image registers hold where each part starts, divided by 4,096, and the Window register
the first beat that is in the lower window.
"""
import mmap
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BEAT = 64
IDENTIFICATION, VERSION = 0x4F564C4D, 2  # "OVLM"; 2: the two windows of memory
REGISTERS = dict(identification=0x000, version=0x004, control=0x008, status=0x00C, image=0x010, cycles=0x014, beats=0x018,
                 progress=0x01C, window=0x020, upper=0x024, encoder=0x040, language=0x080, candidates=0x100)
CONTROL = dict(encoder=0, language=1)
STATUS = dict(busy=0, finished=1, read_error=2, write_error=3, encoder_busy=4, language_busy=5)
CANDIDATES, CANDIDATE_STRIDE, VALID = 20, 256, 31
FRACTION = 256  # values of the best words have 8 fraction bits
# The fields of each setting, in the order of Vision.Start and Language.Start, one register each.
ENCODER = ("patches", "layers", "weights", "ends", "colours", "positions", "hidden", "angles", "queries", "keys", "values",
           "key_scales", "value_scales", "vectors")
LANGUAGE = ("first", "count", "first_layer", "layers", "context", "weights", "hidden", "angles", "keys", "values", "key_scales",
            "value_scales", "states", "history", "words", "word_count")
REGISTER_ADDRESS = 0xA000_0000  # as in openllm-clash's block design
UPPER = 0x8_0000_0000  # the board's upper window of 2 GB, all of it for the weights of the language layers
LOWER = 0x5800_0000    # the last 640 MB of the lower window, for everything else: Linux stays below it (mem=1408M, board/setup.sh)
WINDOW = 2**31
PATIENCE = 120  # seconds for one run of a stage on the board
PART = 2**22  # bytes copied at once into the board's memory


class ChipError(Exception):
    pass


def verdict(path: Path | None, part: str, same: bool) -> None:
    """One line for the summary of `./openvlm report` (board/openvlm): the part (memory, encoder, language or words), then
    "same" or "differs". A part with no line was not run."""
    if path is not None:
        with open(path, "a") as file:
            file.write(f"{part} {'same' if same else 'differs'}\n")


@dataclass(frozen=True)
class Candidate:
    word: int   # row of the word table
    value: int  # times FRACTION


@dataclass(frozen=True)
class Places:
    """Where the chip's beats are: those before `border` in the upper window from `upper` on, the others (up to `total`) in the
    lower window from `lower` on. Physical addresses in bytes."""
    border: int
    total: int
    lower: int = LOWER
    upper: int = UPPER

    def __post_init__(self) -> None:
        for start, bytes_ in self.windows():
            if start % 4096 or start % WINDOW + bytes_ > WINDOW:
                raise ChipError(f"{bytes_} bytes do not fit at {start:#x}")

    @classmethod
    def of(cls, fields: dict[str, int], **places) -> "Places":
        """For a memory image: the weights of the language layers, which come first, in the upper window."""
        return cls(fields["hidden"], fields["total"], **places)

    def windows(self) -> list[tuple[int, int]]:
        """Start and size of each part of the memory, in bytes."""
        return [(start, bytes_) for start, bytes_ in ((self.upper, BEAT * self.border), (self.lower, BEAT * (self.total - self.border)))
                if bytes_]

    def pieces(self, beat: int, bytes_: int) -> list[tuple[int, int, int]]:
        """So many bytes from this beat on, as (physical address, offset in the bytes, length), one piece in each window."""
        found, offset = [], 0
        while offset < bytes_:
            at = BEAT * beat + offset
            if at < BEAT * self.border:
                physical, room = self.upper + at, BEAT * self.border - at
            else:
                physical, room = self.lower + at - BEAT * self.border, BEAT * self.total - at
            if room <= 0:
                raise ChipError(f"beat {beat} and {bytes_} bytes are outside the memory")
            length = min(room, bytes_ - offset)
            found.append((physical, offset, length))
            offset += length
        return found


def require_free_memory(places: Places, path: str = "/proc/iomem") -> None:
    """Stops if Linux uses any of the memory that the chip will overwrite: then the kernel's option mem=1408M is missing
    (board/setup.sh). /proc/iomem shows the addresses only to root."""
    with open(path) as file:
        found = re.findall(r"^\s*([0-9a-f]+)-([0-9a-f]+) : System RAM$", file.read(), re.MULTILINE)
    used = [(int(first, 16), int(last, 16)) for first, last in found]
    if not any(last for _, last in used):
        raise ChipError("cannot see which memory Linux uses: run as root")
    for start, bytes_ in places.windows():
        for first, last in used:
            if first < start + bytes_ and last >= start:
                raise ChipError(f"Linux uses the memory from {first:#x} to {last:#x}, which the chip needs: run ./openvlm setup "
                                "and restart the board (doc/board-setup.md)")


class SimulatedBoard:
    """The board in Verilator (tools/board-simulator.cpp, after `make hardware-board-simulator`; the design "memory_test" after
    `make hardware-memory-test-simulator`). Files given to load and save must
    be inside the repository, which the simulator's container sees at the same path."""

    def __init__(self, places: Places, random: bool = False, design: str = "board", seed: int | None = None) -> None:
        """`random`: a memory that pauses and answers late at random, from `seed` (the simulator's own if None)."""
        self.places = places
        arguments = [str(a) for start, bytes_ in places.windows() for a in (bytes_, start)] + ["random"] * random
        arguments += [str(seed)] * (random and seed is not None)
        self.process = subprocess.Popen([ROOT / "tools" / "simulator.sh", design, "run", *arguments], text=True, bufsize=1,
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
        path = Path(path).resolve()
        for physical, offset, length in self.places.pieces(beat, path.stat().st_size):
            self.reply(f"load {physical} {path} {offset} {length}", "ok")

    def save(self, beat: int, beats: int, path: Path) -> None:
        path = Path(path).resolve()
        pieces = self.places.pieces(beat, BEAT * beats)
        if len(pieces) == 1:
            self.reply(f"save {pieces[0][0]} {pieces[0][2]} {path}", "ok")
            return
        part = path.with_name(path.name + ".part")
        with open(path, "wb") as file:
            for physical, _, length in pieces:
                self.reply(f"save {physical} {length} {part}", "ok")
                file.write(part.read_bytes())
        part.unlink()

    def read(self, beat: int, beats: int) -> bytes:
        """So many beats of the memory, through a file that the simulator's container can see."""
        path = ROOT / "temp" / "host" / "read.bin"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.save(beat, beats, path)
        return path.read_bytes()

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

    def __init__(self, places: Places, path: str = "/dev/mem", registers: int = REGISTER_ADDRESS, iomem: str = "/proc/iomem") -> None:
        import ctypes
        require_free_memory(places, iomem)
        self.places = places
        file = os.open(path, os.O_RDWR | os.O_SYNC)
        try:
            self.page = mmap.mmap(file, mmap.PAGESIZE, offset=registers)
            self.windows = {start: mmap.mmap(file, bytes_, offset=start) for start, bytes_ in places.windows()}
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

    def window(self, physical: int) -> tuple[mmap.mmap, int]:
        """The mapped window that holds this physical address, and the address's place in it."""
        for start, memory in self.windows.items():
            if start <= physical < start + len(memory):
                return memory, physical - start
        raise ChipError(f"{physical:#x} is not mapped")

    def load(self, beat: int, path: Path) -> None:
        """Part after part, because the model is larger than what Linux keeps for itself."""
        with open(path, "rb") as file:
            for physical, offset, length in self.places.pieces(beat, Path(path).stat().st_size):
                memory, at = self.window(physical)
                file.seek(offset)
                for done in range(0, length, PART):
                    part = file.read(min(PART, length - done))
                    memory[at + done : at + done + len(part)] = part

    def save(self, beat: int, beats: int, path: Path) -> None:
        Path(path).write_bytes(self.read(beat, beats))

    def read(self, beat: int, beats: int) -> bytes:
        parts = []
        for physical, _, length in self.places.pieces(beat, BEAT * beats):
            memory, at = self.window(physical)
            parts.append(memory[at : at + length])
        return b"".join(parts)

    def write(self, beat: int, data) -> None:
        data = bytes(data)
        for physical, offset, length in self.places.pieces(beat, len(data)):
            memory, at = self.window(physical)
            memory[at : at + length] = data[offset : offset + length]

    def close(self) -> None:
        del self.words
        self.page.close()
        for memory in self.windows.values():
            memory.close()


class Chip:
    """Both stages of the chip, one run at a time."""

    def __init__(self, board) -> None:
        self.board = board
        found = board.get(REGISTERS["identification"]), board.get(REGISTERS["version"])
        if found != (IDENTIFICATION, VERSION):
            raise ChipError(f"not the expected hardware: identification {found[0]:#x}, version {found[1]}")
        places = board.places
        board.put(REGISTERS["image"], places.lower // 4096)
        board.put(REGISTERS["upper"], places.upper // 4096)
        board.put(REGISTERS["window"], places.border)
        self.cycles = 0        # of the last run
        self.total_cycles = 0

    def setting(self, stage: str, values: dict[str, int]) -> None:
        fields = ENCODER if stage == "encoder" else LANGUAGE
        assert set(values) == set(fields), set(values) ^ set(fields)
        for i, name in enumerate(fields):
            self.board.put(REGISTERS[stage] + 4 * i, values[name])

    def run(self, stage: str) -> None:
        """Start one stage with the setting written last, and wait until it is done."""
        self.board.put(REGISTERS["control"], 1 << CONTROL[stage])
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
        """One pass of the language decoder. With rows of the word table, the 20 best words of each position of the pass, best first."""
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
