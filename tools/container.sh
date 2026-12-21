#!/usr/bin/env bash
# Run a command from haskell/ inside the Haskell container of openllm-clash (build it there with: make image), e.g.
#   tools/container.sh cabal build
#
# That project is mounted read-only: its blocks are used as a library. The volumes with the compiled packages are shared.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
sister=$(cd "$root/../Qwen3-1.7B.clash" && pwd)
image=${HASKELL_IMAGE:-openllm-haskell:local}

if ! docker image inspect "$image" >/dev/null 2>&1; then
  echo "Image $image not found; build it in $sister with: make image" >&2
  exit 1
fi

tty=()
if [[ -t 0 && -t 1 ]]; then tty=(--tty); fi

exec docker run --rm --init --interactive "${tty[@]}" \
  --volume "$root:$root" \
  --volume "$sister:$sister:ro" \
  --volume openllm-cabal-state:/home/haskell/.local/state/cabal \
  --volume openllm-haskell-cache:/home/haskell/.cache \
  --workdir "$root/haskell" \
  "$image" "$@"
