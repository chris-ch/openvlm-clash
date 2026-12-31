"""Compare the cell models of tools/netlist.py with Xilinx's own, for every mode that the netlist uses, in Vivado's simulator.

    python3 tools/cells.py write <folder>     after tools/netlist.py: the test benches, to <folder>/cells/
    python3 tools/cells.py judge <folder>     after tools/cells.tcl has run them: the verdict, and exit 1 if a mode differs

A mode is a kind of cell with its settings (all parameters except the contents, INIT...) and, for each input bit, whether the
netlist ties it to 0 or 1, leaves it open, or drives it. For each mode, one cell with the settings and contents of its first
instance runs twice side by side, as Xilinx's model and as ours; the inputs it drives get random values (addresses often
the same, so that reads meet writes; asynchronous resets rarely), the others what the netlist gives them. Every output bit
that the netlist uses is compared at the end of every cycle. Where Xilinx's model gives x (a collision of a read and a write
that the hardware does not define, for example), the bit is counted apart and not compared.

A mode that the netlist uses in a cell of this design, but that this bench does not reach (an input driven by the design that
in fact never changes, say), is still compared: on random values, so with more than the design needs.
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from netlist import COMPLETE, XILINX, cell, without_comments  # noqa: E402

CYCLES = 3000
CLOCKS = {"C", "CLK", "WCLK", "CLKARDCLK", "CLKBWRCLK"}
RARE = {"CLR", "PRE"}  # asynchronous: one cycle in eight
INSTANCE = re.compile(r"^\s*(?:\(\*[^\n]*?\*\)\s*)*([A-Z][A-Z0-9_]+) (?:#\((.*?)\)\s*)?(\\\S+ |[\w$]+)\s*\((.*?)\);", re.M | re.S)
CONNECTION = re.compile(r"\.(\w+)\(((?:[^()]|\([^()]*\))*)\)")
NOT_A_SETTING = re.compile(r"^(INIT|INITP_|INIT_|MEM_INIT|MATRIX_ID$)")


def ports(models, kind):
    """name: (direction, width) of Xilinx's model."""
    text = re.sub(r"`ifdef XIL_TIMING.*?`endif", "", without_comments((models / f"{kind}.v").read_text()), flags=re.S)
    begin = text.index(f"module {kind}")
    header = text[begin:text.index(");", begin)]
    found, direction, width = {}, None, 1
    for item in re.sub(r"#\s*\((?:[^()]|\([^()]*\))*\)", "", header).split("(", 1)[1].split(","):
        declared = re.match(r"\s*(input|output|inout)\b\s*(?:(?:wire|reg|tri0|tri1|signed)\s+)*(?:\[(\d+):(\d+)\])?\s*(\w+)", item)
        if declared:
            direction, high, low, name = declared.groups()
            width = int(high) - int(low) + 1 if high else 1
        else:
            name = item.strip()
        if direction and re.fullmatch(r"\w+", name):
            found[name] = (direction, width)
    if not found:  # the old style: the directions in the body
        for direction, high, low, names in re.findall(r"^\s*(input|output|inout)\s+(?:wire\s+|reg\s+|tri[01]\s+)?(?:\[(\d+):(\d+)\])?\s*([\w\s,]+);", text[begin:], re.M):
            for name in names.split(","):
                found[name.strip()] = (direction, int(high) - int(low) + 1 if high else 1)
    return found


DECLARATION = re.compile(r"^\s*(?:\(\*.*?\*\)\s*)*(?:wire|input|output|inout|reg)\s+(?:signed\s*)?\[(\d+):(\d+)\]\s*(\\\S+|[\w$]+)", re.M)


def bits_of(value, width, widths):
    """The bits of a connection, the highest first: 0 or 1 for a constant, n for a net, u for an unconnected net; or None.
    `widths` gives the buses declared in the module."""
    value = value.strip()
    items = [item.strip() for item in value[1:-1].split(",")] if value.startswith("{") else [value]
    out = []
    for item in items:
        literal = re.fullmatch(r"(\d+)'([bhd])([0-9A-Fa-f_]+)", item)
        if literal:
            size, base, digits = int(literal[1]), literal[2], literal[3].replace("_", "")
            number = int(digits, {"b": 2, "h": 16, "d": 10}[base])
            out += [str(number >> i & 1) for i in reversed(range(size))]
        else:
            # A net, or part of a bus: [a:b] gives a - b + 1 bits.
            part = re.search(r"\[(\d+):(\d+)\]\s*$", item)
            count = widths.get(item, abs(int(part[1]) - int(part[2])) + 1 if part else 1)
            out += ["u" if "UNCONNECTED" in item else "n"] * count
    return "".join(out) if len(out) == width else None


def modes(netlist, models):
    """{kind: {mode: [count, parameters of the first instance]}}, and the cells whose connections could not be read."""
    found, unread, known = defaultdict(dict), [], {}
    for module in re.split(r"^module ", netlist, flags=re.M)[1:]:
        widths = {name.strip(): abs(int(high) - int(low)) + 1 for high, low, name in DECLARATION.findall(module)}
        instances(module, widths, models, found, unread, known)
    return found, unread, known


def instances(module, widths, models, found, unread, known):
    for kind, parameters, name, body in INSTANCE.findall(module):
        if kind in ("GND", "VCC") or not (models / f"{kind}.v").exists():
            continue
        known.setdefault(kind, ports(models, kind))
        settings = tuple((k, v.strip()) for k, v in CONNECTION.findall(parameters or ""))
        connected = {k: v for k, v in CONNECTION.findall(body)}
        pattern = []
        for port, (direction, width) in known[kind].items():
            value = connected.get(port, "").strip()
            bits = "o" * width if not value else bits_of(value, width, widths)
            if bits is None:
                unread.append(f"{kind} {name.strip()} {port}")
                bits = "?" * width
            pattern.append((port, bits))
        key = (tuple(s for s in settings if not NOT_A_SETTING.match(s[0])), tuple(pattern))
        entry = found[kind].setdefault(key, [0, settings])
        entry[0] += 1


def bench(kind, kind_modes, known, models):
    """One module that runs all modes of a kind, Xilinx's and ours side by side; and our model renamed to MODEL_<kind>."""
    lines = [f"module bench_{kind};", "reg clk = 0;", "integer cycle, j, compared, wrong, undefined;"]
    checks, stimulus = [], []
    for n, ((_, pattern), (count, settings)) in enumerate(kind_modes.items()):
        xilinx, ours = [], []
        for port, bits in pattern:
            direction, width = known[port]
            if direction == "input":
                if port in CLOCKS and (port != "C" or kind.startswith("FD")) and set(bits) <= {"n"}:
                    xilinx.append(f".{port}(clk)"); ours.append(f".{port}(clk)")
                    continue
                if set(bits) == {"o"}:
                    ours.append(f".{port}({width}'d0)")  # Verilator sees 0 there; Xilinx's model sees it open
                    continue
                lines.append(f"reg [{width - 1}:0] r{n}_{port} = 0;")
                if "n" in bits:
                    rare = "($random & 7) == 0" if port in RARE else None
                    stimulus.append((n, port, width, rare))
                value = "{" + ",".join(("1'b" + b) if b in "01" else ("1'b0" if b == "o" else f"r{n}_{port}[{width - 1 - i}]")
                                       for i, b in enumerate(bits)) + "}"
                xilinx.append(f".{port}({value})"); ours.append(f".{port}({value})")
            elif direction == "output":
                lines.append(f"wire [{width - 1}:0] x{n}_{port}, m{n}_{port};")
                xilinx.append(f".{port}(x{n}_{port})"); ours.append(f".{port}(m{n}_{port})")
                used = [width - 1 - i for i, b in enumerate(bits) if b != "u" and b != "o"]
                if used:
                    checks.append((n, port, used))
        parameters = ", ".join(f".{k}({v})" for k, v in settings)
        lines.append(f"{kind} #({parameters}) x{n} ({', '.join(xilinx)});")
        lines.append(f"MODEL_{kind} #({parameters}) m{n} ({', '.join(ours)});")
        lines.append(f"integer c{n} = 0, w{n} = 0, u{n} = 0;")
    lines.append("always #5000 clk = ~clk;")
    lines.append("initial begin")
    lines.append("  #200000;  // after Xilinx's global reset")
    lines.append(f"  for (cycle = 0; cycle < {CYCLES}; cycle = cycle + 1) begin")
    lines.append("    @(negedge clk); #2000;")
    for n, port, width, rare in stimulus:
        words = "{" + ",".join(["$random"] * ((width + 31) // 32)) + "}"
        if rare:
            lines.append(f"    r{n}_{port} = {rare} ? {words} : 0;")
        elif "ADDR" in port:
            # Low bits at random; the others change every 64 cycles, so that reads and writes often meet.
            lines.append(f"    r{n}_{port} = (cycle % 64 == 0 ? {words} : r{n}_{port}) & ~{width}'h1FF | {words} & {width}'h1FF;")
        else:
            lines.append(f"    r{n}_{port} = {words};")
    lines.append("    @(posedge clk); #3500;")
    for n, port, used in checks:
        lines.append(f"    for (j = 0; j < {max(used) + 1}; j = j + 1) if ({' || '.join(f'j == {u}' for u in used) if len(used) < 8 else '1'}) begin")
        lines.append(f"      if (x{n}_{port}[j] !== 1'b0 && x{n}_{port}[j] !== 1'b1) u{n} = u{n} + 1;")
        lines.append(f"      else begin c{n} = c{n} + 1; if (m{n}_{port}[j] !== x{n}_{port}[j]) begin")
        lines.append(f"        if (w{n} < 3) $display(\"DIFFERENCE {kind} mode {n} cycle %0d {port}[%0d]: Xilinx %b, ours %b\", cycle, j, x{n}_{port}[j], m{n}_{port}[j]);")
        lines.append(f"        w{n} = w{n} + 1; end end")
        lines.append("    end")
    lines.append("  end")
    for n, ((_, _), (count, _)) in enumerate(kind_modes.items()):
        lines.append(f"  $display(\"MODE {kind} {n} cells {count} compared %0d wrong %0d undefined %0d\", c{n}, w{n}, u{n});")
    lines.append("  $finish;")
    lines.append("end")
    lines.append("endmodule")
    model = re.sub(rf"\bmodule {kind}\b", f"module MODEL_{kind}", cell(kind, models))
    return "\n".join(lines) + "\n", model


def write(folder):
    models = folder / "unisims"
    netlist = (folder / "netlist.v").read_text()
    found, unread, known = modes(netlist, models)
    if unread:
        sys.exit("error: connections not understood, extend tools/cells.py: " + "; ".join(unread[:5]))
    for kind in found:  # every cell of the netlist in a mode
        everywhere = len(re.findall(rf"\b{kind} (?:#\(|\\|\w)", netlist))
        if everywhere != sum(c for c, _ in found[kind].values()):
            sys.exit(f"error: {everywhere} cells {kind} in the netlist, but {sum(c for c, _ in found[kind].values())} read")
    out = folder / "cells"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.v"):
        old.unlink()
    kinds = []
    for kind in sorted(found):
        if kind in COMPLETE and kind not in ("MUXF7", "MUXF8"):
            continue
        text, model = bench(kind, found[kind], known[kind], models)
        (out / f"bench_{kind}.v").write_text("`timescale 1ps/1ps\n" + text)
        (out / f"model_{kind}.v").write_text("`timescale 1ps/1ps\n" + model + "\n")
        kinds.append(kind)
        print(f"{kind}: {len(found[kind])} modes, {sum(c for c, _ in found[kind].values())} cells")
    (out / "kinds.txt").write_text("\n".join(kinds) + "\n")


def judge(folder):
    out = folder / "cells"
    kinds = (out / "kinds.txt").read_text().split()
    bad, total = [], 0
    for kind in kinds:
        log = out / f"{kind}.log"
        text = log.read_text() if log.exists() else ""
        lines = re.findall(r"^MODE (\S+) (\d+) cells (\d+) compared (\d+) wrong (\d+) undefined (\d+)", text, re.M)
        expected = len(re.findall(r"^\s*MODEL_", (out / f"bench_{kind}.v").read_text(), re.M))
        if len(lines) != expected:
            bad.append(f"{kind}: the simulation did not finish (see {log})")
            continue
        for _, n, cells, compared, wrong, undefined in lines:
            total += 1
            if int(wrong) or not int(compared):
                bad.append(f"{kind} mode {n} ({cells} cells): {wrong} of {compared} bits differ, {undefined} undefined")
        compared = sum(int(x[3]) for x in lines)
        undefined = sum(int(x[5]) for x in lines)
        print(f"{kind}: {len(lines)} modes, {compared:,} bits compared, {sum(int(x[4]) for x in lines)} differ, {undefined:,} undefined in Xilinx's model")
        for line in re.findall(r"^DIFFERENCE.*", text, re.M)[:6]:
            print("  " + line)
    if bad:
        sys.exit("error: the models of tools/netlist.py differ from Xilinx's:\n  " + "\n  ".join(bad))
    print(f"all {total} modes of the netlist's cells behave as Xilinx's models")


if __name__ == "__main__":
    command, where = sys.argv[1], Path(sys.argv[2])
    {"write": write, "judge": judge}[command](where)
