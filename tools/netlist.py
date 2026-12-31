# Copied from openllm-clash, commit 425b9d6 (branch split-multipliers), tools/netlist.py, under the MIT licence
# (Copyright (c) 2025-2026 Christophe Alexandre). Changed here: the design inside the wrapper is "board"; models for RAM32X1D,
# RAM64X1D and RAM32M; a block RAM model that follows the width of each port and its enables; the parsing that tools/cells.py
# shares, which compares every mode of every cell in the netlist with Xilinx's own model.
"""Prepare the netlist of the built chip for Verilator, for tools/simulator.sh: python3 tools/netlist.py <folder> <board folder>.

Reads netlist.v and Xilinx's simulation models (unisims/) from the folder, as tools/netlist.tcl leaves them there, and writes
  netlist_top.v   the chip, inside a module with the ports of the board design
  cells.v         the cells it uses

Verilator does not accept all of Xilinx's models. The DSP slices and UltraRAMs are theirs, with small changes. The others are
written here, and only do what this chip needs: a new kind of cell stops the build here, and tools/cells.py compares each mode
that the netlist uses (settings, and inputs tied to a constant or left open) with Xilinx's model, so a new mode is noticed too.
"""
import re
import sys
from pathlib import Path

GLOBALS = "module glbl; wire GSR = 1'b0, GTS = 1'b0, PRLD = 1'b0, GRESTORE = 1'b0; endmodule\n"
LETTERS = "ABCDEFGH"


def without_comments(text):
    return re.sub(r"//.*", "", re.sub(r"/\*.*?\*/", "", text, flags=re.S))


def flip_flop(condition, value, asynchronous=False):
    edge = f" or posedge {condition}" if asynchronous else ""
    return f"reg q = INIT; assign Q = q; always @(posedge C{edge}) if ({condition}) q <= {value}; else if (CE) q <= D;"


def lut_memory(letters, write_address):
    """64 words of one bit for each letter."""
    return ("".join(f"reg [63:0] m{x} = INIT_{x}; assign DO{x} = m{x}[ADDR{x}];\n" for x in letters)
            + "always @(posedge WCLK) if (WE) begin " + "".join(f"m{x}[{write_address}] <= DI{x}; " for x in letters) + "end")


def lut_memory_of_pairs(letters, write_address):
    """32 words of two bits for each letter."""
    return ("".join(f"reg [1:0] m{x}[0:31]; assign DO{x} = m{x}[ADDR{x}];\n" for x in letters)
            + "integer i; initial for (i = 0; i < 32; i = i + 1) begin " + "".join(f"m{x}[i] = INIT_{x}[2*i+:2]; " for x in letters) + "end\n"
            + "always @(posedge WCLK) if (WE) begin " + "".join(f"m{x}[{write_address}] <= DI{x}; " for x in letters) + "end")


def dual_port_bit(address_bits):
    """2 ** address_bits words of one bit, written and read at A, read at DPRA."""
    a = "{" + ",".join(f"A{i}" for i in reversed(range(address_bits))) + "}"
    d = "{" + ",".join(f"DPRA{i}" for i in reversed(range(address_bits))) + "}"
    return f"reg [{2 ** address_bits - 1}:0] m = INIT; assign SPO = m[{a}], DPO = m[{d}]; always @(posedge WCLK) if (WE) m[{a}] <= D;"


def block_memory(bits, wide):
    """A block RAM of `bits` data bits: each port as wide as its READ_WIDTH and WRITE_WIDTH (9, 18, 36, or 72 for RAMB36E2 and
    36 for RAMB18E2: one read port A and one write port B, as wide as both). Enables and output registers with their clock
    enables; reads give the old data. Not modelled, and found by tools/cells.py if the netlist uses them: resets, widths 1 to
    4, writing into a port in WRITE_FIRST, cascades, ECC."""
    contents = ",".join(f"INIT_{i:02X}" for i in reversed(range(bits // 256)))
    parity = ",".join(f"INITP_{i:02X}" for i in reversed(range(bits // 2048)))
    half, top = wide // 2, bits.bit_length() - 2
    return f"""
localparam [{bits - 1}:0] I0 = {{{contents}}};
localparam [{bits // 8 - 1}:0] P0 = {{{parity}}};
localparam H = {half}, FULL = {wide * 9 // 8};
localparam SDP_READ = READ_WIDTH_A == FULL, SDP_WRITE = WRITE_WIDTH_B == FULL;
function integer data_bits(input integer w); data_bits = w == 72 ? 64 : w == 36 ? 32 : w == 18 ? 16 : w == 9 ? 8 : w; endfunction
function integer low_bits(input integer w); low_bits = w == 72 ? 6 : w == 36 ? 5 : w == 18 ? 4 : w == 9 ? 3 : 0; endfunction
localparam RA = data_bits(READ_WIDTH_A), RB = data_bits(READ_WIDTH_B), WA = data_bits(WRITE_WIDTH_A), WB = data_bits(WRITE_WIDTH_B);
localparam SRA = RA >= 8 ? RA : 8, SRB = RB >= 8 ? RB : 8;  // widths of the reads, for the unused port too
localparam LRA = low_bits(READ_WIDTH_A), LRB = low_bits(READ_WIDTH_B), LWA = low_bits(WRITE_WIDTH_A), LWB = low_bits(WRITE_WIDTH_B);
reg [{bits - 1}:0] m = I0;
reg [{bits // 8 - 1}:0] p = P0;
wire [{top}:0] ra = ADDRARDADDR[{top}:0] >> LRA << LRA, rb = ADDRBWRADDR[{top}:0] >> LRB << LRB;
wire [{top}:0] wa = ADDRARDADDR[{top}:0] >> LWA << LWA, wb = ADDRBWRADDR[{top}:0] >> LWB << LWB;
reg [H-1:0] qa = 0, qb = 0, qa2 = 0, qb2 = 0;
reg [H/8-1:0] pa = 0, pb = 0, pa2 = 0, pb2 = 0;
integer k;
always @(posedge CLKARDCLK) begin
  if (ENARDEN) begin
    if (SDP_READ) begin qa <= m[ra+:H]; qb <= m[ra+H+:H]; pa <= p[ra/8+:H/8]; pb <= p[(ra+H)/8+:H/8]; end
    else if (RA >= 8) begin qa <= m[ra+:SRA]; pa <= p[ra/8+:SRA/8]; end
  end
  if (ENBWREN && !SDP_READ && RB >= 8) begin qb <= m[rb+:SRB]; pb <= p[rb/8+:SRB/8]; end
  if (REGCEAREGCE) begin qa2 <= qa; pa2 <= pa; end
  if (SDP_READ ? REGCEAREGCE : REGCEB) begin qb2 <= qb; pb2 <= pb; end
  for (k = 0; k < 8; k = k + 1) begin
    if (SDP_WRITE) begin  // bytes of A, then of B
      if (ENBWREN && k < H/4 && WEBWE[k%(H/4)]) begin
        m[wb+8*k+:8] <= k < H/8 ? DINADIN[8*(k%(H/8))+:8] : DINBDIN[8*(k%(H/8))+:8];
        p[wb/8+k] <= k < H/8 ? DINPADINP[k%(H/8)] : DINPBDINP[k%(H/8)];
      end
    end else begin
      if (ENARDEN && WA >= 8 && k < WA/8 && WEA[k%(H/8)]) begin m[wa+8*k+:8] <= DINADIN[8*k%H+:8]; p[wa/8+k] <= DINPADINP[k%(H/8)]; end
      if (ENBWREN && WB >= 8 && k < WB/8 && WEBWE[k%(H/8)]) begin m[wb+8*k+:8] <= DINBDIN[8*k%H+:8]; p[wb/8+k] <= DINPBDINP[k%(H/8)]; end
    end
  end
end
wire SECOND = SDP_READ ? DOA_REG : DOB_REG;
assign DOUTADOUT = DOA_REG ? qa2 : qa, DOUTPADOUTP = DOA_REG ? pa2 : pa;
assign DOUTBDOUT = SECOND ? qb2 : qb, DOUTPBDOUTP = SECOND ? pb2 : pb;"""


CARRY = """wire [8:0] c; assign c[0] = CI;
genvar i; generate for (i = 0; i < 8; i = i + 1) begin: g
  wire ci = i == 4 && CARRY_TYPE == "DUAL_CY4" ? CI_TOP : c[i];
  assign O[i] = S[i] ^ ci, c[i+1] = S[i] ? ci : DI[i], CO[i] = c[i+1];
end endgenerate"""

# Xilinx's ports and parameters are kept for these.
BODIES = {
    **{f"LUT{n}": "assign O = INIT[{" + ",".join(f"I{i}" for i in reversed(range(n))) + "}];" for n in range(1, 7)},
    "FDRE": flip_flop("R", 0), "FDSE": flip_flop("S", 1), "FDCE": flip_flop("CLR", 0, True), "FDPE": flip_flop("PRE", 1, True),
    "SRL16E": "reg [15:0] r = INIT; assign Q = r[{A3,A2,A1,A0}]; always @(posedge CLK) if (CE) r <= {r[14:0], D};",
    "SRLC32E": "reg [31:0] r = INIT; assign Q = r[A], Q31 = r[31]; always @(posedge CLK) if (CE) r <= {r[30:0], D};",
    "CARRY8": CARRY,
    "RAM32M16": lut_memory_of_pairs(LETTERS, "ADDRH"), "RAM32M": lut_memory_of_pairs("ABCD", "ADDRD"),
    "RAM64M8": lut_memory(LETTERS, "ADDRH"), "RAM64M": lut_memory("ABCD", "ADDRD"),
    "RAM32X1D": dual_port_bit(5), "RAM64X1D": dual_port_bit(6),
    "RAMB18E2": block_memory(16384, 32), "RAMB36E2": block_memory(32768, 64),
}
COMPLETE = {
    "MUXF7": "module MUXF7(output O, input I0, I1, S); assign O = S ? I1 : I0; endmodule",
    "MUXF8": "module MUXF8(output O, input I0, I1, S); assign O = S ? I1 : I0; endmodule",
    "GND": "module GND(output G); assign G = 1'b0; endmodule",
    "VCC": "module VCC(output P); assign P = 1'b1; endmodule",
}
XILINX = ("DSP48E2", "URAM288")


def cell(name, models):
    if name in COMPLETE:
        return COMPLETE[name]
    text = (models / f"{name}.v").read_text()
    if name in XILINX:
        # Verilator has no undriven signals: every input counts as connected.
        text = re.sub(r"\b\w+(?:\[[^\]]*\])? *!== *\d*'bz+", "1'b1", text)
        text = re.sub(r"\b\w+(?:\[[^\]]*\])? *=== *\d*'bz+", "1'b0", text)
        return re.sub(r"\btri[01]\b", "wire", text)
    text = re.sub(r"`ifdef XIL_TIMING.*?`endif", "", without_comments(text), flags=re.S)
    begin = text.index(f"module {name}")
    return text[begin:text.index(");", begin) + 2] + "\n" + BODIES[name] + "\nendmodule"


def main():
    folder, board = map(Path, sys.argv[1:])
    models = folder / "unisims"
    netlist = re.sub(r"`timescale.*\n", "", (folder / "netlist.v").read_text())
    netlist = netlist[:netlist.rindex("`ifndef GLBL")]  # Xilinx's own globals, at the end
    known = {path.stem for path in models.glob("*.v")}
    used = sorted(known & set(re.findall(r"^\s+([A-Z][A-Z0-9_]+) (?:#\(|\\?\w)", netlist, re.M)))
    unknown = [name for name in used if name not in BODIES and name not in COMPLETE and name not in XILINX]
    if unknown:
        sys.exit(f"error: no model for {', '.join(unknown)}, add it to {__file__}")
    top = re.sub(r"\(\*.*?\*\)\s*", "", (board / "design_ports.v").read_text())
    top = top.replace("module design_ports", "module netlist_top").replace("board inner (", "glbl glbl();\nsystem_model_0 inner (")
    unit = "`timescale 1ps/1ps\n"
    (folder / "netlist_top.v").write_text(unit + top + GLOBALS + netlist)
    (folder / "cells.v").write_text(unit + "\n\n".join(cell(name, models) for name in used) + "\n")
    print("cells:", " ".join(used))


if __name__ == "__main__":
    main()
