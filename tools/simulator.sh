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
#
# The compiler runs 4 jobs at a time, to leave memory for the rest of the computer.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
design=${1:-}
[[ $design =~ ^(encoder|language|chip|board|memory_test)$ ]] || { sed -n '2,11p' "$0" >&2; exit 2; }
folder=$root/temp/simulator/$design
mkdir -p "$folder"
container=(docker run --rm --init --interactive --env CCACHE_DISABLE=1 --user "$(id -u):$(id -g)"
  --volume "$root:$root" --workdir "$folder" --entrypoint bash "${VERILATOR_IMAGE:-verilator/verilator:latest}")

case ${2:-} in
  build)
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
    [[ $# -ge 1 ]] || { sed -n '2,11p' "$0" >&2; exit 2; }
    if [[ $design == board || $design == memory_test ]]; then exec "${container[@]}" -c 'exec ./build/Vdesign "$@"' simulator "$@"; fi
    name=$root/data/results/$1
    shift
    exec "${container[@]}" -c 'exec ./build/Vdesign "$@"' simulator "$name" "$@"
    ;;
  *) sed -n '2,11p' "$0" >&2; exit 2 ;;
esac
