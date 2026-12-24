#!/bin/bash
# Build only the engine and its acceptance tools. This does not install drivers or build ROCm.
set -euo pipefail
# Catch toolchain diagnostics and unchecked GPU errors even if the producer exits 0.
if [[ ${1:-} != --checked-log ]]; then
  exec bash "$(dirname -- "$0")/checked-log.sh" bash "$0" --checked-log "$@"
fi
shift
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
src=${1:?Usage: build.sh PREPARED_SOURCE [BUILD_DIRECTORY]}
out=${2:-$root/build}
hp=${ROCM_PATH:-/opt/rocm}
export ROCM_PATH="$hp" HIP_PATH="$hp" HIP_PLATFORM=amd HIP_COMPILER=clang HIP_RUNTIME=rocclr
export PATH="$hp/bin:$hp/llvm/bin:$PATH" LD_LIBRARY_PATH="$hp/lib:$hp/lib/rocm_sysdeps${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for kernel in native taps mmvq; do
  test -s "$src/engine/src/kernels/cuda/vega20_${kernel}.hip"
done
test -x "$hp/llvm/bin/clang++"
bitcode=${HIP_DEVICE_LIB_PATH:-$hp/lib/llvm/amdgcn/bitcode}
if [[ ! -d $bitcode && -d $hp/amdgcn/bitcode ]];then bitcode=$hp/amdgcn/bitcode;fi
test -d "$bitcode"
cmake -G Ninja -S "$src/engine" -B "$out" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_COMPILE_WARNING_AS_ERROR=ON -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_AMD_COMMUNITY_TUNING=OFF -DSTRATA_HIP_GFX906=OFF -DSTRATA_VEGA20_HIP=ON -DSTRATA_HIP_WAVE32_KERNELS=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 -DGPU_TARGETS=gfx906 -DCMAKE_HIP_COMPILER="$hp/llvm/bin/clang++" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$hp" \
  "-DCMAKE_PREFIX_PATH=$hp;$hp/lib/rocm_sysdeps" "-DCMAKE_HIP_FLAGS=--rocm-path=$hp --rocm-device-lib-path=$bitcode" \
  -DSTRATA_PARITY_PROMPT_ATTN=ON -DSTRATA_PORTABLE=ON \
  -DSTRATA_VEGA20_PACKED_IQ="${VEGA20_PACKED_IQ:-OFF}" -DSTRATA_VEGA20_PACKED_K="${VEGA20_PACKED_K:-OFF}" \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_SKIP_RPATH=ON
mapfile -t targets < "$root/tools/engine-targets"
if [[ ${CONFIG_ONLY:-0} == 1 ]];then exit 0;fi
cmake --build "$out" --parallel "${JOBS:-8}" --target "${targets[@]}"
python3 "$root/tools/check-binary.py" "$out/strata" | tee "$out/wave64-proof.txt"
"$out/strata" --version
