#!/usr/bin/env bash
# gpu-sim-qtd8 entry point.  The measurement runs through the queue; this script only
# submits it, waits for it, and prints where the arms landed.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W=$(cd "$HERE/../.." && pwd)
# Project invariant (tests/test_pin_coverage.py): every experiment run.sh pins the
# BLAS/OpenMP pools, so the measurement is not contaminated by box load.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
LABEL="qtd8: which layer refuses a modelled device (3 arms)"
job=$(ts -L "$LABEL" --max-runtime 10m -- bash "$HERE/run_arms.sh")
echo "queued: $job"
ts -w "$job" || { echo "FAILED: job $job did not finish exit 0"; exit 1; }
echo "arms written under $HERE/arms"
# The record is a function of the committed arms and this job id, written by ONE writer so
# a re-run cannot invent a different metrics.json from the same measurements.
python3 "$HERE/record.py" "$job"
