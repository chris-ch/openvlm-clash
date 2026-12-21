#!/usr/bin/env bash
# Place and route one generated block alone for the KR260: name, then one or more clocks in MHz. All clocks run at the same
# time (about 4 GB of memory each). Reports go to temp/reports/<block>-<MHz>. The Vivado script is that of openllm-clash.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
unit=$1; shift
script=$(realpath ../Qwen3-1.7B.clash/tools/synth.tcl)
rtl=$PWD/$(dirname "$(find "temp/verilog/$unit" -name "$unit.v" | head -1)")
for mhz in "$@"; do
  out=$PWD/temp/reports/$unit-$mhz
  mkdir -p "$out"
  (cd "$out" && vivado -mode batch -nojournal -log vivado.log -source "$script" -tclargs "$rtl" "$unit" "$out" "$mhz" >/dev/null) &
done
wait
for mhz in "$@"; do
  out=temp/reports/$unit-$mhz
  grep -E '^(RESULT|ERROR)' "$out/vivado.log" || echo "no result, see $out/vivado.log"
  grep -E '\| (CLB LUTs|CLB Registers|Block RAM Tile|URAM|DSPs) ' "$out/utilization.rpt" || true
done
