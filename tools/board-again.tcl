# Placing and routing again, with other strategies, for the project that tools/board.tcl left in
# OUT_DIR/project: its block design and synthesis are kept. Same reports and RESULT lines as that script.
# vivado -mode batch -source board-again.tcl -tclargs OUT_DIR STRATEGY...
# Each STRATEGY is a Vivado strategy, or strategy:directive to change the directive of routing only. They run side by side,
# one implementation run each; the best one that routes, and meets the clock if one does, gives the bitstream.
set OUT_DIR [lindex $argv 0]
set tries [lrange $argv 1 end]

open_project $OUT_DIR/project/board.xpr
open_bd_design [get_files system.bd]
set real [get_property CONFIG.FREQ_HZ [get_bd_pins ps/pl_clk0]]
puts "RESULT clock: $real Hz"

set runs {}
set n 0
foreach try $tries {
    incr n
    lassign [split $try :] strategy routing
    set run again_$n
    if {[llength [get_runs -quiet $run]]} { delete_runs $run }
    create_run $run -parent_run synth_1 -flow [get_property FLOW [get_runs impl_1]] -strategy $strategy
    if {$routing ne ""} { set_property STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE $routing [get_runs $run] }
    lappend runs $run
    puts "RESULT try $run: $try"
}
launch_runs $runs -to_step write_bitstream -jobs 8
foreach run $runs { catch { wait_on_run $run } }

set best ""
foreach run $runs {
    if {[get_property PROGRESS [get_runs $run]] ne "100%"} { puts "RESULT $run: failed, [get_property STATUS [get_runs $run]]"; continue }
    set slack [get_property STATS.WNS [get_runs $run]]
    puts "RESULT $run: routed, slack $slack ns"
    if {$best eq "" || $slack > $bestSlack} { set best $run; set bestSlack $slack }
}
if {$best eq ""} { puts "ERROR: no strategy routed"; exit 1 }
puts "RESULT kept: $best"

current_run -implementation [get_runs $best]
open_run $best

# Vivado 2025.2 can lose a register when it splits a wide product over several DSP slices: an input that comes from the
# neighbouring slice then arrives a cycle early. Timing reports and simulations of the Verilog do not show it, see
# wideProduct in haskell/src/OpenVLM/Arithmetic.hs.
set suspects [get_cells -hierarchical -filter {REF_NAME == DSP48E2 && ((A_INPUT == CASCADE && AREG == 0) || (B_INPUT == CASCADE && BREG == 0))}]
puts "RESULT DSP slices that may have lost a register: [llength $suspects]"
if {[llength $suspects]} { puts "ERROR: do not use this chip, see: [lrange $suspects 0 4]"; exit 1 }

report_utilization -file $OUT_DIR/utilization.rpt
report_utilization -hierarchical -hierarchical_depth 4 -file $OUT_DIR/utilization_by_block.rpt
report_timing_summary -file $OUT_DIR/timing.rpt
report_timing -max_paths 5 -file $OUT_DIR/worst_paths.rpt
report_power -file $OUT_DIR/power.rpt
write_hw_platform -fixed -include_bit -force $OUT_DIR/openvlm.xsa
file copy -force $OUT_DIR/project/board.runs/$best/system_wrapper.bit $OUT_DIR/openvlm.bit
set setup [get_timing_paths]
puts [format "RESULT complete chip: clock %.1f MHz, slack %.3f ns, hold slack %.3f ns" \
    [expr {$real / 1e6}] [get_property SLACK $setup] [get_property SLACK [get_timing_paths -hold]]]
puts "RESULT worst path: [get_property STARTPOINT_PIN $setup] -> [get_property ENDPOINT_PIN $setup], [get_property LOGIC_LEVELS $setup] levels"
