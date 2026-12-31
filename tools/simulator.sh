#!/usr/bin/env bash
# The vision encoder, the language decoder, both stages (chip) or the whole board simulated with Verilator, in its official container (as in
# openllm-clash).
#
#   tools/simulator.sh encoder|language|chip build               compile it, from the Verilog of "synth.sh <design>_simulation"
#   tools/simulator.sh encoder|language|chip run <name> [pausing]  run it on data/results/<name>; see tools/<design>-simulator.cpp,
#                                                                 and for the chip tools/language-simulator.cpp
#   tools/simulator.sh board build                               compile the board, from the Verilog of "synth.sh board"
#   tools/simulator.sh board run <bytes> <address> [random]      start it, driven through its registers: see tools/board-simulator.cpp
#   tools/simulator.sh memory_test build|run ...                 the same for the memory test (OpenVLM.Board.MemoryTest), which has
#                                                                 the board's connections
#   tools/simulator.sh netlist build|run ...                     the board as Vivado synthesised it, from the checkpoint in temp/board,
#                                                                 with tools/netlist.tcl and tools/netlist.py; far slower
#
# The compiler runs 4 jobs at a time, to leave memory for the rest of the computer.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
design=${1:-}
[[ $design =~ ^(encoder|language|chip|board|memory_test|netlist)$ ]] || { sed -n '2,13p' "$0" >&2; exit 2; }
folder=$root/temp/simulator/$design
mkdir -p "$folder"
container=(docker run --rm --init --interactive --env CCACHE_DISABLE=1 --user "$(id -u):$(id -g)"
  --volume "$root:$root" --workdir "$folder" --entrypoint bash "${VERILATOR_IMAGE:-verilator/verilator:latest}")

case ${2:-} in
  build)
    if [[ $design == netlist ]]; then
      cd "$folder"
      # The netlist part is copied from openllm-clash, commit 425b9d6, tools/simulator.sh (MIT licence); changed here: our
      # board's bench, 4 jobs, and Verilog 2005 (a wire of ours is called "inside"). The C++ compiler gets less optimisation: the netlist gives it far more code.
      vivado -mode batch -nojournal -log vivado.log -source "$root/tools/netlist.tcl" -tclargs "$root/temp/board" "$folder" >/dev/null \
        || { tail -5 vivado.log; exit 1; }
      python3 "$root/tools/netlist.py" "$folder" "$root/temp/board"
      # Our models of the cells against Xilinx's, for every mode that the netlist uses (not in openllm-clash).
      python3 "$root/tools/cells.py" write "$folder"
      vivado -mode batch -nojournal -nolog -source "$root/tools/cells.tcl" -tclargs "$folder" >cells.txt || { tail -5 cells.txt; exit 1; }
      python3 "$root/tools/cells.py" judge "$folder" | tail -1
      exec "${container[@]}" -c "
        verilator --cc --exe --build -j 4 --threads ${THREADS:-4} -O3 --no-timing --x-assign fast --x-initial fast --noassert -Wno-fatal \
          -Wno-lint -Wno-style --default-language 1364-2005 -CFLAGS '-march=native -std=c++17' -MAKEFLAGS 'OPT_FAST=-O1 OPT_SLOW=-O0 OPT_GLOBAL=-O1' \
          --top-module netlist_top --prefix Vdesign --Mdir build netlist_top.v cells.v $root/tools/board-simulator.cpp \
          >build.txt 2>&1 || { tail -30 build.txt; exit 1; }"
    fi
    bench=$design flags=
    if [[ $design == chip ]]; then bench=language flags=-DCHIP; fi
    top=${design}_simulation
    if [[ $design == board || $design == memory_test ]]; then top=$design bench=board; fi
    rtl=$(find "$root/temp/verilog/$top" -name "$top.v" | head -1)
    exec "${container[@]}" -c "
      verilator --cc --exe --build -j 4 --threads ${THREADS:-4} -O3 --x-assign fast --x-initial fast --noassert -Wno-fatal -Wno-lint \
        --default-language 1364-2005 -CFLAGS '-march=native -std=c++17 $flags' -MAKEFLAGS OPT_FAST=-O2 --top-module $top \
        --prefix Vdesign --Mdir build $(dirname "$rtl")/*.v $root/tools/${bench}-simulator.cpp >build.txt 2>&1 || { tail -30 build.txt; exit 1; }"
    ;;
  run)
    shift 2
    [[ $# -ge 1 ]] || { sed -n '2,13p' "$0" >&2; exit 2; }
    if [[ $design =~ ^(board|memory_test|netlist)$ ]]; then exec "${container[@]}" -c 'exec ./build/Vdesign "$@"' simulator "$@"; fi
    name=$root/data/results/$1
    shift
    exec "${container[@]}" -c 'exec ./build/Vdesign "$@"' simulator "$name" "$@"
    ;;
  *) sed -n '2,13p' "$0" >&2; exit 2 ;;
esac
