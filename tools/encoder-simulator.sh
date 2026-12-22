#!/usr/bin/env bash
# The image encoder simulated with Verilator, in its official container (as in openllm-clash).
#
#   tools/encoder-simulator.sh build              compile it, from the Verilog of "synth.sh encoder_simulation"
#   tools/encoder-simulator.sh run <name> [pausing]   run it on data/results/<name>.bin; see tools/encoder-simulator.cpp
#
# The compiler runs 4 jobs at a time, to leave memory for the rest of the computer.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
folder=$root/temp/simulator/encoder
mkdir -p "$folder"
container=(docker run --rm --init --interactive --env CCACHE_DISABLE=1 --user "$(id -u):$(id -g)"
  --volume "$root:$root" --workdir "$folder" --entrypoint bash "${VERILATOR_IMAGE:-verilator/verilator:latest}")

case ${1:-} in
  build)
    rtl=$(find "$root/temp/verilog/encoder_simulation" -name "encoder_simulation.v" | head -1)
    exec "${container[@]}" -c "
      verilator --cc --exe --build -j 4 --threads ${THREADS:-4} -O3 --x-assign fast --x-initial fast --noassert -Wno-fatal -Wno-lint \
        --default-language 1364-2005 -CFLAGS '-march=native -std=c++17' -MAKEFLAGS OPT_FAST=-O2 --top-module encoder_simulation \
        --prefix Vdesign --Mdir build $(dirname "$rtl")/*.v $root/tools/encoder-simulator.cpp >build.txt 2>&1 || { tail -30 build.txt; exit 1; }"
    ;;
  run)
    shift
    [[ $# -ge 1 ]] || { sed -n '2,6p' "$0" >&2; exit 2; }
    name=$root/data/results/$1
    shift
    exec "${container[@]}" -c 'exec ./build/Vdesign "$@"' simulator "$name" "$@"
    ;;
  *) sed -n '2,6p' "$0" >&2; exit 2 ;;
esac
