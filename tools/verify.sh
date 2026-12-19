#!/bin/bash
# No model files or server setup needed. Pass the build tree and GPU ordinals.
set -euo pipefail
out=${1:?Usage: verify.sh BUILD_DIRECTORY [GPU ...]}; shift
if [[ $# == 0 ]];then set -- 0;fi
unset HSA_OVERRIDE_GFX_VERSION ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export STRATA_AMD_COMMUNITY_TUNING=0
"$out/strata-device" --list-devices
for gpu in "$@"; do
  [[ $gpu =~ ^[0-9]+$ ]] || exit 2
  export HIP_VISIBLE_DEVICES=$gpu
  echo "Checking gfx906 GPU $gpu"
  info=$("$out/strata-device" --selftest)
  printf '%s\n' "$info"
  grep -Eq 'HIP arch +gfx906(:[^ ]*)? wave64 ' <<< "$info" || { echo 'Expected physical gfx906 wave64' >&2; exit 1; }
  "$out/hip_vega20_native"
  "$out/hip_router_fast"
  "$out/hip_intrinsics"
done
