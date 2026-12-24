# tools/synth-paths.tcl -- place and route one generated block for the KR260, as tools/synth.tcl of openllm-clash does but with
# more effort on timing, and group all the paths that are too slow by where they start and end. The names come from the Verilog of Clash, so they point at the signals
# of the Haskell code. The placed design is kept in placed.dcp, to ask more questions later without placing again.
#
#   vivado -mode batch -source tools/synth-paths.tcl -tclargs <verilog dir> <top module> <report dir> <MHz>

lassign $argv RTL_DIR TOP OUT_DIR MHZ
set PART "xck26-sfvc784-2LV-c"

set_param general.maxThreads 8
file mkdir $OUT_DIR
read_verilog [glob -directory $RTL_DIR *.v]
synth_design -top $TOP -part $PART -mode out_of_context
create_clock -name clk -period [expr {1000.0 / $MHZ}] [get_ports clk]
opt_design
place_design -directive ExtraTimingOpt
phys_opt_design -directive AggressiveExplore
write_checkpoint -force $OUT_DIR/placed.dcp
report_utilization -file $OUT_DIR/placed_utilization.rpt
report_utilization -hierarchical -file $OUT_DIR/placed_utilization_by_block.rpt
report_design_analysis -congestion -file $OUT_DIR/placed_congestion.rpt
route_design -directive AggressiveExplore
if {[get_property SLACK [get_timing_paths]] < 0} { phys_opt_design -directive AggressiveExplore }
write_checkpoint -force $OUT_DIR/routed.dcp

report_utilization -file $OUT_DIR/utilization.rpt
report_utilization -hierarchical -file $OUT_DIR/utilization_by_block.rpt
report_timing_summary -file $OUT_DIR/timing.rpt
report_timing -max_paths 20 -file $OUT_DIR/worst_paths.rpt

set path [get_timing_paths -from [all_registers] -to [all_registers]]
set slack [get_property SLACK $path]
puts [format "RESULT %s: slack %.3f ns at %s MHz, fastest clock %.0f MHz" $TOP $slack $MHZ [expr {1000.0 / (1000.0 / $MHZ - $slack)}]]
foreach {label filter} {LUTs {REF_NAME =~ LUT*} Registers {REF_NAME =~ FD*} DSPs {REF_NAME =~ DSP48*} BRAMs {REF_NAME =~ RAMB*} URAMs {REF_NAME =~ URAM*}} {
    puts "RESULT $label (cells): [llength [get_cells -hierarchical -filter $filter]]"
}

# A name without its numbers and indices: the signal of the Haskell code, roughly.
proc signal {pin} {
    set name [get_property NAME [get_cells -of_objects $pin]]
    regsub -all {\[[0-9]+\]} $name {} name
    regsub -all {(_reg|_rep|_i_|_carry|_n_)[^/]*} $name {} name
    regsub -all {_[0-9]+(/|$)} $name {\1} name
    return $name
}

# Every endpoint that fails, with its worst path.
set groups [dict create]
foreach p [get_timing_paths -max_paths 100000 -nworst 1 -slack_lesser_than 0] {
    set key "[signal [get_property STARTPOINT_PIN $p]] -> [signal [get_property ENDPOINT_PIN $p]]"
    set s [get_property SLACK $p]
    if {[dict exists $groups $key]} {
        lassign [dict get $groups $key] n worst levels
        dict set groups $key [list [expr {$n + 1}] [expr {min($worst, $s)}] [expr {max($levels, [get_property LOGIC_LEVELS $p])}]]
    } else {
        dict set groups $key [list 1 $s [get_property LOGIC_LEVELS $p]]
    }
}
set rows {}
dict for {key value} $groups { lappend rows [list {*}$value $key] }
puts "PATHS [llength $rows] groups of failing endpoints, the worst first: endpoints, worst slack, most logic levels, start -> end"
foreach row [lsort -real -index 1 $rows] {
    lassign $row n worst levels key
    puts [format "PATHS %6d %7.3f %3d  %s" $n $worst $levels $key]
}
