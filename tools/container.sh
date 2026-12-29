#!/usr/bin/env bash
# Run a command from haskell/ inside this project's Haskell container (build it once with: make image), e.g.
#   tools/container.sh cabal build
#
# The compiled packages stay in two Docker volumes of this project, openvlm-cabal-state and openvlm-haskell-cache.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
image=${HASKELL_IMAGE:-openvlm-haskell:local}

if ! docker image inspect "$image" >/dev/null 2>&1; then
  echo "Image $image not found; build it with: make image" >&2
  exit 1
fi

tty=()
if [[ -t 0 && -t 1 ]]; then tty=(--tty); fi

exec docker run --rm --init --interactive "${tty[@]}" \
  --volume "$root:$root" \
  --volume openvlm-cabal-state:/home/haskell/.local/state/cabal \
  --volume openvlm-haskell-cache:/home/haskell/.cache \
  --workdir "$root/haskell" \
  "$image" "$@"
