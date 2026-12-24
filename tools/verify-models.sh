#!/bin/bash
# Release capability checks only; no model downloads, GPU work or second server.
set -euo pipefail
root=${1:?Usage: verify-models.sh COMPONENT_OR_BUILD_DIRECTORY}
if [[ -d "$root/lib" ]]; then
  export LD_LIBRARY_PATH="$root/lib:$root/lib/rocm_sysdeps${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
engine=$root/strata
families=$("$engine" --families)
geometry=$("$engine" --geometry)
echo "Geometry: $geometry; GGUF families: $families"
[[ $geometry == flash_next ]] || exit 1
for family in qwen4exp qwen35moe; do
  [[ " $families " == *" $family "* ]] || { echo "Missing $family" >&2; exit 1; }
done
# GGML type IDs for the gate/up and down pairs in prefill_fused_q36_test.cpp.
# This probes the common native expert dispatcher, not the gfx12-only fused kernel.
for pair in 12,13 12,14 13,13 13,14 14,8 8,8; do
  result=$("$engine" --expert-support "$pair,2048,512") || { echo "Missing expert pair $pair" >&2; exit 1; }
  [[ $result == supported ]] || exit 1
done
# Actual GU/down layout pairs found in the 48-layer Flash-Next native IQ3_S index.
for pair in 18,20 18,42 21,20 21,42 22,20 22,42 23,20; do
  result=$("$engine" --expert-support "$pair,2560,640") || { echo "Missing expert pair $pair" >&2; exit 1; }
  [[ $result == supported ]] || exit 1
done
# Actual gate/up and down layouts in the current three-shard Q3_K_M pack.
for pair in 11,6 11,7; do
  result=$("$engine" --expert-support "$pair,2560,640") || { echo "Missing expert pair $pair" >&2; exit 1; }
  [[ $result == supported ]] || exit 1
done
echo 'PASS: two entry points, 6 + 7 + 2 expert layout checks. Actual weights not tested by this check.'
