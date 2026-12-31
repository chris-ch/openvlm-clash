#!/usr/bin/env bash
# Collects everything the KR260 needs in one folder (make board-package): the chip and the memory test as Linux loads them, the
# software of host/ with its Python packages, the memory image of make board-memory, the tokenizer, a picture with Python's results
# for it (make board-expected), and one case to check the chip. Only the files named here go in: the folder is emptied first, and
# the list of what is in it is checked at the end.
#
#   tools/package-board.sh <folder>
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
folder=$1
case=language-memory-picture-4-264-1  # the case of make board-check: encoder layer 0, language layers 0 to 3, 264 positions
expected=data/board/street-1           # make board-expected
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# A folder of make bitstream or make bitstream-memory-test, its make target, and the design's source.
built() {
  grep -q '^RESULT complete chip' "$1/vivado.log" 2>/dev/null && ! grep -qE '^RESULT complete chip: .*slack -' "$1/vivado.log" \
    || { echo "error: $1 has no chip that meets its clock: make $2 first" >&2; exit 1; }
  [[ $1/openvlm.bit -nt $3 && $1/openvlm.bit -nt haskell/src/OpenVLM/Board/MemoryPorts.hs ]] \
    || { echo "error: $1/openvlm.bit is older than the design: make $2" >&2; exit 1; }
}
built temp/board bitstream haskell/src/OpenVLM/Board.hs
built temp/board-memory-test bitstream-memory-test haskell/src/OpenVLM/Board/MemoryTest.hs
[[ -f data/board/model.bin && -f data/board/layout.txt ]] || { echo "error: no data/board: make board-memory first" >&2; exit 1; }
[[ -f data/results/$case/before.bin ]] || { echo "error: no data/results/$case, the case of make board-check" >&2; exit 1; }
[[ -f $expected/words.txt ]] || { echo "error: no $expected: make board-expected first" >&2; exit 1; }
# The software and the guide as committed, so that the package's version says what is in it.
git diff --quiet HEAD -- host board doc/board-testers.md \
  || { echo "error: host/, board/ or doc/board-testers.md have changes that are not committed" >&2; exit 1; }

# bootgen and dtc come with Vivado.
if ! command -v bootgen >/dev/null || ! command -v dtc >/dev/null; then
  echo 'puts "TOOLS $env(XILINX_VIVADO)/bin"' >"$work/where.tcl"
  PATH=$PATH:$(cd "$work" && vivado -mode batch -nojournal -nolog -notrace -source where.tcl | sed -n 's/^TOOLS //p')
fi

rm -rf "$folder"
mkdir -p "$folder"/{host,board,data/board,data/images,data/qwen3.5-4b,data/results/$case,data/expected/street-1}

# A chip as xmutil loads it, from the folder of its build: the bitstream as Linux's FPGA manager takes it, the overlay with the
# clock that Vivado measured, and the description that xmutil wants.
firmware() {
  local from=$1 name=$2 clock
  clock=$(sed -n 's/^RESULT clock: \([0-9]*\) Hz$/\1/p' "$from/vivado.log")
  [[ -n $clock ]] || { echo "error: no clock in $from/vivado.log" >&2; exit 1; }
  mkdir -p "$folder/firmware/$name" "$work/$name"
  sed -e "s/<CLOCK>/<$clock>/" -e "s/\"openvlm.bit.bin\"/\"$name.bit.bin\"/" board/overlay.dts >"$work/$name/$name.dts"
  dtc -@ -q -I dts -O dtb -o "$folder/firmware/$name/$name.dtbo" "$work/$name/$name.dts"
  echo "all:{[destination_device = pl] $PWD/$from/openvlm.bit}" >"$work/$name/$name.bif"
  (cd "$work/$name" && bootgen -arch zynqmp -process_bitstream bin -image "$name.bif" -o "$name.bit.bin" -w on >bootgen.txt) \
    || { cat "$work/$name/bootgen.txt"; exit 1; }
  # bootgen may write the file next to the bitstream instead.
  mv "$(find "$work/$name" "$from" -maxdepth 1 -name '*.bit.bin' | head -1)" "$folder/firmware/$name/$name.bit.bin"
  echo '{"shell_type": "XRT_FLAT", "num_slots": "1"}' >"$folder/firmware/$name/shell.json"
}
firmware temp/board openvlm
firmware temp/board-memory-test openvlm-memory-test

# The software, and what it reads. A big file is a hard link if it can be.
put() { ln "$1" "$2" 2>/dev/null || cp "$1" "$2"; }
cp host/{check,chip,describe,memory,memory_test,picture,prompt}.py "$folder/host/"
cp board/openvlm board/setup.sh "$folder/board/"
mv "$folder/board/openvlm" "$folder/openvlm"
cp data/qwen3.5-4b/{config.json,tokenizer.json,chat_template.jinja,LICENSE} "$folder/data/qwen3.5-4b/"  # what host/prompt.py reads
cp data/images/street-1.jpg "$folder/data/images/"
grep '"street-1"' images/scenes.jsonl >"$folder/data/images/list.jsonl"  # its source, author and licence
cp data/board/layout.txt "$folder/data/board/"
put data/board/model.bin "$folder/data/board/model.bin"
for file in layout.txt passes.txt best.txt before.bin after.bin vectors.bin; do
  put "data/results/$case/$file" "$folder/data/results/$case/$file"
done
echo "$case" >"$folder/data/results/CASE"
for file in colours.bin vectors.bin words.txt; do
  cp "$expected/$file" "$folder/data/expected/street-1/$file"
done
git log -1 --format='%h %cs' >"$folder/VERSION"

# The board may have no internet, so its Python packages come along: Ubuntu 24.04 has Python 3.12.
uv export --project host --no-dev --no-hashes --quiet | grep -E '^[a-z]' >"$work/needed.txt"
uv pip install --quiet --no-deps --only-binary :all: --python-platform aarch64-manylinux_2_28 --python-version 3.12 \
  --target "$folder/packages" -r "$work/needed.txt"
# Nothing else: the files of the package, outside packages/, and those that package-download.sh adds.
wanted="board/setup.sh data/board/layout.txt data/board/model.bin data/expected/street-1/colours.bin
data/expected/street-1/vectors.bin data/expected/street-1/words.txt data/images/list.jsonl data/images/street-1.jpg
data/qwen3.5-4b/chat_template.jinja data/qwen3.5-4b/config.json data/qwen3.5-4b/LICENSE data/qwen3.5-4b/tokenizer.json data/results/CASE
data/results/$case/after.bin data/results/$case/before.bin data/results/$case/best.txt data/results/$case/layout.txt
data/results/$case/passes.txt data/results/$case/vectors.bin firmware/openvlm-memory-test/openvlm-memory-test.bit.bin
firmware/openvlm-memory-test/openvlm-memory-test.dtbo firmware/openvlm-memory-test/shell.json firmware/openvlm/openvlm.bit.bin
firmware/openvlm/openvlm.dtbo firmware/openvlm/shell.json host/check.py host/chip.py host/describe.py host/memory.py
host/memory_test.py host/picture.py host/prompt.py openvlm VERSION"
found=$(cd "$folder" && find . -path ./packages -prune -o -type f -print | sed 's|^\./||' | sort)
if [[ $found != "$(tr ' ' '\n' <<<"$wanted" | sort)" ]]; then
  echo "error: the package does not hold exactly the files it should:" >&2
  diff <(tr ' ' '\n' <<<"$wanted" | sort) <(echo "$found") >&2
  exit 1
fi
du -sh "$folder"
