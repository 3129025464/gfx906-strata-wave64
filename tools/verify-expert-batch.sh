#!/usr/bin/env bash
# Offline CPU only. The private fixture contains real weights and must not be packaged.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ $# != 5 && $# != 6 ]] || [[ $# == 6 && $6 != --pool ]]; then
  echo "Usage: $0 SOURCE BUILD SHARD1 SHARD2 SHARD3 [--pool]" >&2
  exit 2
fi
src=$1
build=$2
tmp=$(mktemp -d)
trap 'rm -f -- "$tmp"/{weights,check,blocks,off,on,pool-off,pool-on}; rmdir -- "$tmp"' EXIT
grep -qx 'STRATA_VEGA20_PACKED_K:BOOL=ON' "$build/CMakeCache.txt"
grep -qx 'STRATA_OWN_CPU_QUANT:BOOL=ON' "$build/CMakeCache.txt"
for lib in strata_quant strata_kernels_cpu; do
  for symbol in vega20_q3_gu vega20_q50_down; do
    nm -C "$build/lib$lib.a" | grep -F "strata::quant::avx2::$symbol(" >/dev/null
  done
done
"${CXX:-g++}" -O3 -std=c++20 -Wall -Wextra -Werror -DNDEBUG \
  -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_OWN_CPU_QUANT=1 -DSTRATA_VEGA20_HIP=1 \
  -I"$src/engine/include" "$here/check-expert-batch.cpp" \
  "$build/libstrata_kernels_cpu.a" "$build/libstrata_quant.a" -ldl -lpthread -lm -o "$tmp/check"
"${CXX:-g++}" -O2 -std=c++20 -Wall -Wextra -Werror \
  -I"$src/engine/include" -I"$src/engine/src/quant" "$here/check-packed-blocks.cpp" \
  "$build/libstrata_quant.a" -o "$tmp/blocks"
python3 -B "$here/sample-experts.py" "$3" "$4" "$5" >"$tmp/weights"
"$tmp/blocks" <"$tmp/weights"
for mode in off on; do
  flag=0
  if [[ $mode == on ]]; then flag=1; fi
  STRATA_VEGA20_EXPERT_BATCH=$flag "$tmp/check" <"$tmp/weights" >"$tmp/$mode"
  if [[ ${6:-} == --pool ]]; then
    STRATA_VEGA20_EXPERT_BATCH=$flag "$tmp/check" --pool <"$tmp/weights" >"$tmp/pool-$mode"
  fi
done
cmp "$tmp/off" "$tmp/on"
sha256sum "$tmp/off" "$tmp/on"
if [[ ${6:-} == --pool ]]; then
  cmp "$tmp/pool-off" "$tmp/pool-on"
  sha256sum "$tmp/pool-off" "$tmp/pool-on"
fi
echo "PASS: grouped and reference outputs identical"
