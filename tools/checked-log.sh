#!/bin/bash
# tee the original diagnostics unchanged. A compiler, CMake or link warning is fatal,
# as is a previously unhandled GPU runtime status in any of the test executables.
set -euo pipefail
log=$(mktemp)
trap 'rm -f -- "$log"' EXIT
"$@" 2>&1 | tee "$log"
# CMake may say compiler checks were skipped after the ABI probe; that is
# not a test skip. Reject explicit test skips, nonzero mismatch counters and
# diagnostics even when a subprocess mistakenly reports a zero exit code.
pattern='(^|[[:space:]])(warning:|error:|fatal:|fail(ed)?([:[:space:]]|$)|[1-9][0-9]* failures?\b|failures=[1-9])|CMake (Warning|Error)|strata GPU status:|^[[:space:]]*skip(ped)?([:[:space:]]|$)'
if grep -Eiq "$pattern" "$log"; then
  echo 'Release check failed: review diagnostics above.' >&2
  exit 1
fi
