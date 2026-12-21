#!/usr/bin/env bash
# Place and route the generated state unit alone for the KR260, once for each clock in MHz, at the same time (about 4 GB of
# memory each). Reports go to temp/reports/state_unit-<MHz>. The Vivado script is that of openllm-clash.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
script=$(realpath ../Qwen3-1.7B.clash/tools/synth.tcl)
rtl=$PWD/$(dirname "$(find temp/verilog/state_unit -name state_unit.v | head -1)")
for mhz in "$@"; do
  out=$PWD/temp/reports/state_unit-$mhz
  mkdir -p "$out"
  (cd "$out" && vivado -mode batch -nojournal -log vivado.log -source "$script" -tclargs "$rtl" state_unit "$out" "$mhz" >/dev/null) &
done
wait
for mhz in "$@"; do
  out=temp/reports/state_unit-$mhz
  grep -E '^(RESULT|ERROR)' "$out/vivado.log" || echo "no result, see $out/vivado.log"
  grep -E '\| (CLB LUTs|CLB Registers|Block RAM Tile|URAM|DSPs) ' "$out/utilization.rpt" || true
done
