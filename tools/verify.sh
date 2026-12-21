#!/bin/bash
# No model files or server setup needed. Pass the build tree and GPU ordinals.
set -euo pipefail
# Catch toolchain diagnostics and unchecked GPU errors even if the producer exits 0.
if [[ ${1:-} != --checked-log ]]; then
  exec bash "$(dirname -- "$0")/checked-log.sh" bash "$0" --checked-log "$@"
fi
shift
out=${1:?Usage: verify.sh BUILD_DIRECTORY [GPU ...]}; shift
if [[ $# == 0 ]];then set -- 0;fi
unset HSA_OVERRIDE_GFX_VERSION ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export STRATA_AMD_COMMUNITY_TUNING=0
bash "$(dirname -- "$0")/verify-models.sh" "$out"
"$out/strata-device" --list-devices
"$out/hip_vega20_schedule"
"$out/hip_vega20_mmvq" --dispatch
for gpu in "$@"; do
  [[ $gpu =~ ^[0-9]+$ ]] || exit 2
  export HIP_VISIBLE_DEVICES=$gpu
  echo "Checking gfx906 GPU $gpu"
  info=$("$out/strata-device" --selftest)
  printf '%s\n' "$info"
  grep -Eq 'HIP arch +gfx906(:[^ ]*)? wave64 ' <<< "$info" || { echo 'Expected physical gfx906 wave64' >&2; exit 1; }
  "$out/hip_vega20_native"
  "$out/hip_vega20_mmvq"
  # Upstream multi-entry vs per-entry tests, isolated from any serving mode override.
  (unset STRATA_EXP_MODE; STRATA_KQ_SPLIT=1 "$out/iq_multi_parity")
  "$out/hip_router_fast"
  "$out/hip_intrinsics"
done
# Peer access is optional, even on a dual-card host. Never silently count a skip as a pass.
if [[ ${CHECK_PEER:-0} == 1 ]]; then
  if [[ $# != 2 || $1 == "$2" ]]; then echo 'Pass two distinct GPU ordinals for CHECK_PEER=1' >&2; exit 2; fi
  HIP_VISIBLE_DEVICES="$1,$2" HIP_MEM_POOL_USE_VM=0 "$out/hip_vega20_taps"
fi
# FULL=1 adds prefill, recurrent state, attention, and multi-GPU checks. Run only on idle cards.
if [[ ${FULL:-0} == 1 ]]; then
  for gpu in "$@"; do
    export HIP_VISIBLE_DEVICES=$gpu
    for t in hip_vega20_wave hip_prefill_gemm hip_gemm_f16_io_parity hip_q2_zero hip_qsa_nr_parity \
        hip_expert_cache_staging hip_handoff hip_mapped_alias hip_native_qsa_score hip_prefill_native_batch \
        hip_gdn_rec_head hip_gdn_chunked hip_prefill_gr_write_norm_parity; do
      echo "GPU $gpu: $t"
      "$out/$t"
    done
    "$out/hip_gdn_chunked" --off
    "$out/hip_gdn_chunked" --default
    "$out/qsa_parity" --selftest
    "$out/qsa_topk_parity" --selftest
    (unset QSA_BENCH_DECODE; "$out/qsa_select_bench" 32768 256 3 262144; "$out/qsa_select_bench" 262144 64 3 262144)
  done
  unset HIP_VISIBLE_DEVICES
  for t in mgpu_device_set_test mgpu_placement_test mgpu_transport_choice_test mgpu_pcie_link_test \
      mgpu_device_guard_test mgpu_probe_test mgpu_transport_test; do
    "$out/$t"
  done
  "$out/strata" --version
fi
