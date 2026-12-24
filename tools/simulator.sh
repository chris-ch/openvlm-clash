#!/usr/bin/env bash
# The image encoder or the language part simulated with Verilator, in its official container (as in openllm-clash).
#
#   tools/simulator.sh encoder|language build               compile it, from the Verilog of "synth.sh encoder_simulation" or
#                                                            "synth.sh language_simulation"
#   tools/simulator.sh encoder|language run <name> [pausing]  run it on data/results/<name>; see tools/<design>-simulator.cpp
#
# The compiler runs 4 jobs at a time, to leave memory for the rest of the computer.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
design=${1:-}
[[ $design == encoder || $design == language ]] || { sed -n '2,7p' "$0" >&2; exit 2; }
folder=$root/temp/simulator/$design
mkdir -p "$folder"
container=(docker run --rm --init --interactive --env CCACHE_DISABLE=1 --user "$(id -u):$(id -g)"
  --volume "$root:$root" --workdir "$folder" --entrypoint bash "${VERILATOR_IMAGE:-verilator/verilator:latest}")

case ${2:-} in
  build)
    rtl=$(find "$root/temp/verilog/${design}_simulation" -name "${design}_simulation.v" | head -1)
    exec "${container[@]}" -c "
      verilator --cc --exe --build -j 4 --threads ${THREADS:-4} -O3 --x-assign fast --x-initial fast --noassert -Wno-fatal -Wno-lint \
        --default-language 1364-2005 -CFLAGS '-march=native -std=c++17' -MAKEFLAGS OPT_FAST=-O2 --top-module ${design}_simulation \
        --prefix Vdesign --Mdir build $(dirname "$rtl")/*.v $root/tools/${design}-simulator.cpp >build.txt 2>&1 || { tail -30 build.txt; exit 1; }"
    ;;
  run)
    shift 2
    [[ $# -ge 1 ]] || { sed -n '2,7p' "$0" >&2; exit 2; }
    name=$root/data/results/$1
    shift
    exec "${container[@]}" -c 'exec ./build/Vdesign "$@"' simulator "$name" "$@"
    ;;
  *) sed -n '2,7p' "$0" >&2; exit 2 ;;
esac
