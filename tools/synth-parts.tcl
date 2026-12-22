# tools/synth-parts.tcl -- synthesise one block only (no placing), and count its LUTs and registers by the first part of their names.
# The names come from the Verilog of Clash, so they point at the signals of the Haskell code. Rough: Vivado names a LUT after
# one of the signals it computes.
#
#   vivado -mode batch -source tools/synth-parts.tcl -tclargs <verilog dir> <top module> <report dir>

lassign $argv RTL_DIR TOP OUT_DIR
set_param general.maxThreads 8
file mkdir $OUT_DIR
read_verilog [glob -directory $RTL_DIR *.v]
synth_design -top $TOP -part xck26-sfvc784-2LV-c -mode out_of_context
report_utilization -hierarchical -file $OUT_DIR/utilization_by_block.rpt

# Only the cells of the top module itself, not of the blocks inside it.
proc parts {filter} {
    set counts [dict create]
    foreach cell [get_cells -filter "$filter && PARENT == \"\""] {
        set name [get_property NAME $cell]
        regsub {^\\?} $name {} name
        regsub {(_reg|_i|_carry|\[|_[0-9]+$|__[0-9]+).*$} $name {} name
        dict incr counts $name
    }
    return [lsort -stride 2 -index 1 -integer -decreasing $counts]
}
foreach {label filter} {LUTs {REF_NAME =~ LUT*} Registers {REF_NAME =~ FD*} LUTRAMs {REF_NAME =~ RAM*M* || REF_NAME =~ SRL*}} {
    set total 0
    set list [parts $filter]
    foreach {name count} $list { incr total $count }
    puts "PARTS $label in the top itself: $total"
    foreach {name count} [lrange $list 0 59] { puts [format "PARTS   %6d  %s" $count $name] }
}
