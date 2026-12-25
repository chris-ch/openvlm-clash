import re

import pytest

from chip import (CANDIDATE_STRIDE, CANDIDATES, CONTROL, ENCODER, IDENTIFICATION, LANGUAGE, REGISTERS, ROOT, STATUS, VALID, VERSION,
                  Candidate, Chip, ChipError, LOWER, Places, require_free_memory)

MAP = (ROOT / "haskell" / "src" / "OpenVLM" / "Board" / "RegisterMap.hs").read_text()
NAMES = dict(identification="Identification", version="Version", control="Control", status="Status", image="Image", cycles="Cycles",
             beats="Beats", progress="Progress", window="Window", upper="Upper", encoder="EncoderStart", language="LanguageStart", candidates="Candidates")


def haskell(name: str) -> int:
    return int(re.search(rf"^{name}\s*=\s*(\w+)", MAP, re.MULTILINE).group(1), 0)


def test_the_addresses_are_those_of_the_hardware():
    for name, register in NAMES.items():
        assert REGISTERS[name] == 4 * int(re.search(rf"^  {register}\s*->\s*(\d+)", MAP, re.MULTILINE).group(1)), name
    assert (IDENTIFICATION, VERSION) == (haskell("identification"), haskell("version"))
    assert (CONTROL["encoder"], CONTROL["language"]) == (haskell("encoderBit"), haskell("languageBit"))
    for name, bit in STATUS.items():
        assert bit == haskell(re.sub(r"_(\w)", lambda m: m.group(1).upper(), name) + "Bit"), name
    assert (CANDIDATES, CANDIDATE_STRIDE, VALID) == (haskell("candidateCount"), haskell("candidateStride"), haskell("validBit"))


def test_the_settings_have_the_fields_of_the_hardware():
    layers = (ROOT / "haskell" / "src" / "OpenVLM" / "Encoder" / "Layers.hs").read_text(), \
             (ROOT / "haskell" / "src" / "OpenVLM" / "Language" / "Layers.hs").read_text()
    for text, fields in zip(layers, (ENCODER, LANGUAGE)):
        body = re.search(r"^data Start = Start\n(.*?)\n  \}", text, re.MULTILINE | re.DOTALL).group(1)
        assert len(re.findall(r"^  [{,] (\w+)", body, re.MULTILINE)) == len(fields) <= 16


class FakeBoard:
    """Registers that answer like the hardware: a start ends at once, with these candidates."""

    def __init__(self, candidates=(), status=1 << STATUS["finished"]):
        self.places, self.values, self.written = Places(1000, 3000), {}, []
        self.values[REGISTERS["identification"]], self.values[REGISTERS["version"]] = IDENTIFICATION, VERSION
        self.status = status
        for lane, word, row, value in candidates:
            at = REGISTERS["candidates"] + lane * CANDIDATE_STRIDE + 8 * word
            self.values[at], self.values[at + 4] = 1 << VALID | row, value & 0xFFFF_FFFF

    def put(self, address, value):
        self.written.append((address, value))
        self.values[address] = value

    def get(self, address):
        return self.status if address == REGISTERS["status"] else self.values.get(address, 0)

    def wait(self):
        pass


def test_a_pass_writes_its_setting_starts_and_reads_the_best_words():
    board = FakeBoard([(0, 0, 123456, 2000), (0, 1, 7, -5), (1, 0, 9, 1)])
    chip = Chip(board)
    assert board.written == [(REGISTERS["image"], 0x5_8000), (REGISTERS["upper"], 0x80_0000), (REGISTERS["window"], 1000)]
    setting = {name: i for i, name in enumerate(LANGUAGE)} | {"count": 2, "word_count": 248320}
    lists = chip.think(setting)
    assert board.written[3:19] == [(REGISTERS["language"] + 4 * i, setting[name]) for i, name in enumerate(LANGUAGE)]
    assert board.written[19:] == [(REGISTERS["control"], 2), (REGISTERS["status"], 2)]
    assert lists == [[Candidate(123456, 2000), Candidate(7, -5)], [Candidate(9, 1)]]


def test_without_rows_of_the_word_table_no_words_are_read():
    chip = Chip(FakeBoard([(0, 0, 1, 1)]))
    assert chip.think({name: 0 for name in LANGUAGE} | {"count": 1}) == []


def test_errors_of_the_memory_stop_the_software():
    chip = Chip(FakeBoard(status=1 << STATUS["finished"] | 1 << STATUS["read_error"]))
    with pytest.raises(ChipError, match="read_error"):
        chip.encode({name: 0 for name in ENCODER})


def test_other_hardware_is_refused():
    board = FakeBoard()
    board.values[REGISTERS["identification"]] = 0x1234
    with pytest.raises(ChipError, match="not the expected hardware"):
        Chip(board)


def test_the_weights_are_in_the_upper_window_and_the_rest_in_the_lower():
    places = Places(1000, 3000)
    assert places.windows() == [(0x8_0000_0000, 64_000), (0x5800_0000, 128_000)]
    assert places.pieces(990, 64 * 20) == [(0x8_0000_0000 + 64 * 990, 0, 640), (0x5800_0000, 640, 640)]
    assert places.pieces(1500, 64) == [(0x5800_0000 + 64 * 500, 0, 64)]
    with pytest.raises(ChipError):
        places.pieces(2999, 128)
    with pytest.raises(ChipError):
        Places(1000, 2**26)  # 4 GB do not fit into the lower window


def iomem(tmp_path, *regions):
    path = tmp_path / "iomem"
    path.write_text("".join(f"{first:08x}-{last:08x} : System RAM\n  00200000-01ffffff : Kernel code\n" for first, last in regions))
    return str(path)


def test_the_board_stops_if_linux_uses_the_chips_memory(tmp_path):
    places = Places(30_542_912, 30_542_912 + 9_000_000)  # the weights, then about 0.58 GB
    require_free_memory(places, iomem(tmp_path, (0, LOWER - 1)))  # mem=1408M
    for regions in ([(0, 0x7FEF_FFFF)], [(0, LOWER - 1), (0x8_0000_0000, 0x8_7FFF_FFFF)], [(0, 0), (0, 0)]):
        with pytest.raises(ChipError):
            require_free_memory(places, iomem(tmp_path, *regions))
