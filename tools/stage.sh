#!/bin/bash
# Put only the deployable engine in a new Docker build context; never COPY a model directory.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
out=${1:?Usage: stage.sh BUILD_DIRECTORY NEW_CONTEXT}
ctx=${2:?Specify a new context directory}
mkdir -- "$ctx"
# Docker copies the directory modes too; uid 1000 must be able to traverse them.
umask 022
dst=$ctx/prefix
mkdir -p "$dst/bin" "$dst/share/doc/strata" "$dst/lib"
for bin in strata strata-topo strata-device; do install -m755 "$out/$bin" "$dst/bin/$bin"; done
hp=${ROCM_PATH:-/opt/rocm}
install -m644 "${LIBOMP_PATH:-$hp/lib/llvm/lib/libomp.so}" "$dst/lib/libomp.so"
install -m644 "$root/LICENSE" "$root/NOTICE" "$out/wave64-proof.txt" "$dst/share/doc/strata/"
grep -qx "engine_sha256=$(sha256sum "$dst/bin/strata" | cut -d' ' -f1)" "$dst/share/doc/strata/wave64-proof.txt"
install -m644 "$root/Dockerfile" "$ctx/Dockerfile"
