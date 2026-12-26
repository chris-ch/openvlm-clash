#!/usr/bin/env bash
# Collects everything the KR260 needs in one folder (make board-package): the chip as Linux loads it, the software of host/ with
# its Python packages, the memory image of make board-memory, the tokenizer, a picture, and one small case to check the chip.
#
#   tools/package-board.sh <folder>
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
folder=$1
case=language-memory-picture-1-264-0  # the case of make board-check
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

grep -q '^RESULT complete chip' temp/board/vivado.log && ! grep -qE '^RESULT complete chip: .*slack -' temp/board/vivado.log \
  || { echo "error: temp/board has no chip that meets its clock: make bitstream first" >&2; exit 1; }
[[ temp/board/openvlm.bit -nt haskell/src/OpenVLM/Board.hs ]] || { echo "error: temp/board/openvlm.bit is older than the design" >&2; exit 1; }
[[ -f data/board/model.bin && -f data/board/layout.txt ]] || { echo "error: no data/board: make board-memory first" >&2; exit 1; }
[[ -f data/results/$case/before.bin ]] || { echo "error: no data/results/$case, the case of make board-check" >&2; exit 1; }
clock=$(sed -n 's/^RESULT clock: \([0-9]*\) Hz$/\1/p' temp/board/vivado.log)
[[ -n $clock ]] || { echo "error: no clock in temp/board/vivado.log" >&2; exit 1; }

# bootgen and dtc come with Vivado.
if ! command -v bootgen >/dev/null || ! command -v dtc >/dev/null; then
  echo 'puts "TOOLS $env(XILINX_VIVADO)/bin"' >"$work/where.tcl"
  PATH=$PATH:$(cd "$work" && vivado -mode batch -nojournal -nolog -notrace -source where.tcl | sed -n 's/^TOOLS //p')
fi

rm -rf "$folder"
mkdir -p "$folder"/{firmware/openvlm,host,board,data/board,data/images,data/qwen3.5-4b,data/results}

# The chip: the bitstream as Linux's FPGA manager takes it, the overlay with the clock that Vivado measured, and the description
# that xmutil wants.
sed "s/<CLOCK>/<$clock>/" board/overlay.dts >"$work/openvlm.dts"
dtc -@ -q -I dts -O dtb -o "$folder/firmware/openvlm/openvlm.dtbo" "$work/openvlm.dts"
echo "all:{[destination_device = pl] $PWD/temp/board/openvlm.bit}" >"$work/openvlm.bif"
(cd "$work" && bootgen -arch zynqmp -process_bitstream bin -image openvlm.bif -o openvlm.bit.bin -w on >bootgen.txt) \
  || { cat "$work/bootgen.txt"; exit 1; }
mv "$(find "$work" temp/board -maxdepth 1 -name 'openvlm.bit.bin' | head -1)" "$folder/firmware/openvlm/openvlm.bit.bin"
echo '{"shell_type": "XRT_FLAT", "num_slots": "1"}' >"$folder/firmware/openvlm/shell.json"

# The software, and what it reads.
cp host/*.py "$folder/host/"
cp board/openvlm board/setup.sh "$folder/board/"
mv "$folder/board/openvlm" "$folder/openvlm"
cp data/qwen3.5-4b/{tokenizer.json,chat_template.jinja,LICENSE} "$folder/data/qwen3.5-4b/"
cp data/images/street-1.jpg "$folder/data/images/"
grep '"street-1"' images/scenes.jsonl >"$folder/data/images/list.jsonl"  # its source, author and licence
cp data/board/layout.txt "$folder/data/board/"
ln data/board/model.bin "$folder/data/board/model.bin" 2>/dev/null || cp data/board/model.bin "$folder/data/board/"
mkdir -p "$folder/data/results/$case"
for file in data/results/$case/*; do
  ln "$file" "$folder/$file" 2>/dev/null || cp "$file" "$folder/$file"
done
echo "$case" >"$folder/data/results/CASE"
git log -1 --format='%h %cs' >"$folder/VERSION"

# The board may have no internet, so its Python packages come along: Ubuntu 24.04 has Python 3.12.
uv export --project host --no-dev --no-hashes --quiet | grep -E '^[a-z]' >"$work/needed.txt"
uv pip install --quiet --no-deps --only-binary :all: --python-platform aarch64-manylinux_2_28 --python-version 3.12 \
  --target "$folder/packages" -r "$work/needed.txt"
du -sh "$folder"
