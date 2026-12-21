#!/usr/bin/env bash
# Generate Verilog with Clash, to temp/verilog/state_unit. Runs in the container, see `make hardware-size`.
set -euo pipefail

cd "$(dirname "$0")"
sister=../../Qwen3-1.7B.clash/haskell
OUT=../temp/verilog/state_unit
rm -rf "$OUT"  # Clash refuses to write over files of an interrupted run
mkdir -p "$OUT" ../temp/clash

# Clash doesn't read the cabal file, so pass on its default extensions.
mapfile -t EXTENSIONS < <(awk '/default-extensions:/ {on = 1; next} /^ *[a-z-]+:/ {on = 0} on && NF {print "-X" $1}' openvlm.cabal)

cabal build -v1 lib:openvlm
cabal exec -- clash --verilog -isrc -i"$sister/src" -hidir ../temp/clash -odir ../temp/clash \
  "${EXTENSIONS[@]}" -main-is stateUnitTop -outputdir "$OUT" src/OpenVLM/State/Unit.hs
