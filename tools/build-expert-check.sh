#!/bin/bash
# Standalone, opt-in real-weight parity check for the pinned Linux HIP build.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ ${1:-} != --checked-log ]]; then
  exec bash "$here/checked-log.sh" bash "$0" --checked-log "$@"
fi
shift
src=${1:?Usage: build-expert-check.sh PREPARED_SOURCE BUILD_DIRECTORY}
out=${2:?Missing build directory}
hp=${ROCM_PATH:-/opt/rocm}
export LD_LIBRARY_PATH="$hp/lib:$hp/lib/rocm_sysdeps${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
grep -q '^CMAKE_HIP_ARCHITECTURES:.*=gfx906$' "$out/CMakeCache.txt"
tool=expert-check
if [[ $# == 3 && ${3:-} == --bench-packed-k ]]; then tool=bench-packed-k;
elif [[ $# != 2 ]]; then echo "Usage: build-expert-check.sh SOURCE BUILD [--bench-packed-k]" >&2; exit 2; fi
"${CXX:-c++}" -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -D__HIP_PLATFORM_AMD__=1 \
  -DSTRATA_USE_HIP=1 -DSTRATA_VEGA20_HIP=1 -isystem "$hp/include" -I"$src/engine/include" \
  -c "$here/$tool.cpp" -o "$out/$tool.o"
"$hp/llvm/bin/clang++" --rocm-path="$hp" --offload-arch=gfx906 -O3 -Werror \
  "$out/$tool.o" -o "$out/$tool" "$out/libstrata_kernels.a" "$out/libstrata_core.a" \
  -ldl "$out/libstrata_kernels_cpu.a" "$out/libstrata_quant.a" "$hp/lib/libamdhip64.so" -lm
