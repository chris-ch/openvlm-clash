#!/usr/bin/env bash
# Generate Verilog with Clash, to temp/verilog/<block>. Runs in the container, see `make hardware-size`.
set -euo pipefail

cd "$(dirname "$0")"
case ${1:-} in
  state_unit)          top=stateUnitTop;         source=src/OpenVLM/State/Unit.hs ;;
  vector_unit) top=vectorUnitTop; source=src/OpenVLM/VectorUnit.hs ;;
  matrix_engine)       top=matrixEngineTop;      source=src/OpenVLM/Engine.hs ;;
  attention)           top=attentionTop;         source=src/OpenVLM/Attention/Unit.hs ;;
  converter)           top=converterTop;         source=src/OpenVLM/Converter.hs ;;
  convolution)         top=convolutionTop;       source=src/OpenVLM/Language/Convolution.hs ;;
  gates)               top=gatesTop;             source=src/OpenVLM/Language/Gates.hs ;;
  encoder)             top=encoderTop;           source=src/OpenVLM/Vision/Layers.hs; limit=-fclash-spec-limit=100 ;;
  encoder_simulation)  top=encoderSimulationTop; source=src/OpenVLM/Vision/Layers.hs; limit=-fclash-spec-limit=100 ;;
  language)            top=languageTop;          source=src/OpenVLM/Language/Layers.hs; limit=-fclash-spec-limit=100 ;;
  language_simulation) top=languageSimulationTop; source=src/OpenVLM/Language/Layers.hs; limit=-fclash-spec-limit=100 ;;
  chip)                top=chipTop;              source=src/OpenVLM/Chip.hs; limit=-fclash-spec-limit=100 ;;
  chip_simulation)     top=chipSimulationTop;    source=src/OpenVLM/Chip.hs; limit=-fclash-spec-limit=100 ;;
  board)               top=boardTop;             source=src/OpenVLM/Board.hs; limit=-fclash-spec-limit=100 ;;
  memory_test)         top=memoryTestTop;        source=src/OpenVLM/Board/MemoryTest.hs ;;
  *) echo "usage: synth.sh state_unit|vector_unit|matrix_engine|attention|converter|convolution|gates|encoder|encoder_simulation|language|language_simulation|chip|chip_simulation|board|memory_test" >&2; exit 1 ;;
esac
OUT=../temp/verilog/$1
limit=${limit:--fclash-spec-limit=20}  # the default of Clash; the whole encoder needs more
rm -rf "$OUT"  # Clash refuses to write over files of an interrupted run
mkdir -p "$OUT" ../temp/clash

# Clash doesn't read the cabal file, so pass on its default extensions.
mapfile -t EXTENSIONS < <(awk '/default-extensions:/ {on = 1; next} /^ *[a-z-]+:/ {on = 0} on && NF {print "-X" $1}' openvlm.cabal)

cabal build -v1 lib:openvlm
cabal exec -- clash --verilog "$limit" -isrc -hidir ../temp/clash -odir ../temp/clash \
  "${EXTENSIONS[@]}" -main-is "$top" -outputdir "$OUT" "$source"
