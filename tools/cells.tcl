# tools/cells.tcl -- run the benches that tools/cells.py wrote, each in Vivado's simulator with Xilinx's own model of the cell.
#
#   vivado -mode batch -source tools/cells.tcl -tclargs <folder> [<kind>]   (the folder of tools/netlist.tcl; benches in
#                                                                        <folder>/cells; all kinds, or only one)

lassign $argv FOLDER ONLY
set out [file normalize $FOLDER/cells]
set glbl $::env(XILINX_VIVADO)/data/verilog/src/glbl.v
cd $out
# Vivado's own compiler links the simulation, but does not look for the C start files where Debian and Ubuntu keep them.
if {[file exists /usr/lib/x86_64-linux-gnu/crt1.o]} {
    set ::env(LIBRARY_PATH) [join [concat /usr/lib/x86_64-linux-gnu [expr {[info exists ::env(LIBRARY_PATH)] ? $::env(LIBRARY_PATH) : ""}]] :]
}
set file [open kinds.txt]
set kinds [split [string trim [read $file]]]
close $file
if {$ONLY ne ""} { set kinds [list $ONLY] }
foreach kind $kinds {
    set log $out/$kind.log
    file delete -force xsim.dir
    if {[catch {
        exec xvlog -nolog $glbl $out/../unisims/$kind.v $out/model_$kind.v $out/bench_$kind.v > $log.build 2>@1
        exec xelab -nolog work.bench_$kind work.glbl -s bench_$kind >> $log.build 2>@1
        exec xsim -nolog bench_$kind -R > $log 2>@1
    } problem]} {
        puts "RESULT cells $kind: did not run ($problem)"
    } else {
        puts "RESULT cells $kind: ran"
    }
}
