# Copied from openllm-clash, commit 425b9d6 (branch split-multipliers), tools/netlist.tcl, under the MIT licence
# (Copyright (c) 2025-2026 Christophe Alexandre). Changed here: the path of the board folder in the usage line.
# tools/netlist.tcl -- write the chip as Vivado built it from the Verilog, as a netlist to simulate, with the models of its cells.
#
#   vivado -mode batch -source tools/netlist.tcl -tclargs temp/board <output folder>

lassign $argv BOARD OUT_DIR
file mkdir $OUT_DIR
open_checkpoint $BOARD/project/board.runs/system_model_0_synth_1/system_model_0.dcp
write_verilog -mode funcsim -force $OUT_DIR/netlist.v
set models {}
foreach folder [list $::env(XILINX_VIVADO)/data $::env(XILINX_VIVADO)/../data] {
    if {[file isdirectory $folder/verilog/src/unisims]} { set models $folder/verilog/src/unisims }
}
if {$models eq ""} { puts "ERROR: Vivado's simulation models not found"; exit 1 }
file delete -force $OUT_DIR/unisims
file copy $models $OUT_DIR/unisims
