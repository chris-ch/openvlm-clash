import re

from chip import ROOT
from memory_test import IDENTIFICATION, OPERATIONS, REGISTERS, VERSION

MAP = (ROOT / "haskell" / "src" / "OpenVLM" / "Board" / "RegisterMap.hs").read_text()


def haskell(name: str) -> int:
    return int(re.search(rf"^{name}\s*=\s*(\w+)", MAP, re.MULTILINE).group(1), 0)


def test_the_addresses_are_those_of_the_hardware():
    names = {re.sub(r"(?<!^)([A-Z])", r"_\1", n).lower(): int(a) for n, a in re.findall(r"^  Test(\w+)\s*->\s*(\d+)", MAP, re.MULTILINE)}
    assert {name: 4 * address for name, address in names.items()} == REGISTERS
    assert (IDENTIFICATION, VERSION) == (haskell("testIdentification"), haskell("testVersion"))
    assert (OPERATIONS["fill"], OPERATIONS["check"]) == (haskell("fillCode"), haskell("checkCode"))
