#!/usr/bin/env bash
# Pack the folder for the board into one file for testers, with the licences and the guide (make board-download). A release on
# GitHub takes files of at most 2 GiB, so the file is cut into parts of 1,900 MiB (one part if it is
# smaller); the .sha256 file lists them all.
#
#   tools/package-download.sh <folder from package-board.sh> <output folder>
#
# Adapted from openllm-clash, commit 8322be9, tools/package-download.sh, under the MIT licence (Copyright (c) 2025-2026
# Christophe Alexandre).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
folder=$1 out=$2
[[ -x $folder/openvlm ]] || { echo "error: no $folder: make board-package first" >&2; exit 1; }
version=$(git describe --always --dirty --exclude '*')
if [[ $version == *-dirty ]]; then echo "error: there are changes that are not committed: commit them first, so that the version says what is in the package" >&2; exit 1; fi
echo "$version $(git log -1 --format=%cs)" >"$folder/VERSION"
rm -f "$folder/packages/.lock"

cp doc/board-testers.md "$folder/README.md"
cp LICENSE "$folder/LICENSE"
cp data/qwen3.5-4b/LICENSE "$folder/LICENSE-Qwen3.5"
cat >"$folder/NOTICE" <<'END'
OpenVLM Clash, https://github.com/chris-ch/openvlm-clash: MIT licence, see LICENSE.

data/ contains Qwen3.5-4B by the Qwen team, https://huggingface.co/Qwen/Qwen3.5-4B: Apache License 2.0, see LICENSE-Qwen3.5.
The model was changed: data/board/model.bin has its weights rounded to 4 bits and arranged for this chip, and data/results
holds memory images made from it, data/expected its results for the street picture. The files in data/qwen3.5-4b are unchanged. This project is not affiliated with or endorsed
by the Qwen team or AMD.

data/images/street-1.jpg is "Martin Annis Crossing (1)" by Peacearth, CC BY-SA 4.0, from
https://commons.wikimedia.org/wiki/File:Martin_Annis_Crossing_(1).jpg (see data/images/list.jsonl).

packages/ contains unchanged Python packages for the board, each with its own licence in its .dist-info folder,
except tokenizers: Apache License 2.0, the same text as LICENSE-Qwen3.5.
END

mkdir -p "$out"
file=openvlm-kria-$version.tar.gz
rm -f "$out"/openvlm-kria-*
# Without the name of the user who packed it.
tar --create --owner=0 --group=0 --numeric-owner --sort=name -C "$(dirname "$folder")" "$(basename "$folder")" | gzip -1 >"$out/$file"
cd "$out"
split --bytes=1900M --numeric-suffixes=1 --suffix-length=1 "$file" "$file.part"   # one part if it is small enough
rm "$file"
sha256sum "$file".part* | tee "$file.sha256"
ls -lh
