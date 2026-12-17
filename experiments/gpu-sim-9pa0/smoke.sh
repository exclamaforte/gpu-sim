#!/usr/bin/env bash
# gpu-sim-9pa0 smoke: 2 ranks first (isolates the harness), then 8 ranks (the bead's rank count).
# One GPU job, because each queue wait is far longer than both runs together.
set -uo pipefail
ROOT=${GPU_SIM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
# injp: THIS artifact's dir (the COPY the staleness stage runs in);
# ROOT stays the tree, for src/ and the landed siblings.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rc2=0; rc8=0
echo "=== SMOKE 2 ranks (1:1, 262144 B, 1 iteration) ==="
RUN_DIR="$ROOT/.lab/tmp/build-9pa0/smoke2-$(date +%H%M%S)" N=2 ITERS=1 ARM=1to1 \
    BYTES_SMALL=262144 BYTES_LARGE=262144 bash "$EXP/run.sh" 2>&1 | tail -6
rc2=${PIPESTATUS[0]}
echo "=== SMOKE 2 ranks rc=$rc2 ==="
if [[ $rc2 -ne 0 ]]; then echo "SMOKE STOP: the 2-rank arm failed, so the 8-rank arm would only measure the same failure"; exit 1; fi
echo "=== SMOKE 8 ranks (1:1, 262144 B, 1 iteration) ==="
RUN_DIR="$ROOT/.lab/tmp/build-9pa0/smoke8-$(date +%H%M%S)" N=8 ITERS=1 ARM=1to1 \
    BYTES_SMALL=262144 BYTES_LARGE=262144 bash "$EXP/run.sh" 2>&1 | tail -8
rc8=${PIPESTATUS[0]}
echo "=== SMOKE SUMMARY: 2 ranks rc=$rc2, 8 ranks rc=$rc8 ==="
exit $(( rc2 || rc8 ? 1 : 0 ))
