#!/usr/bin/env bash
# gpu-sim-9jpn: the fix lives in the harness, so this runs THAT branch's tests, then generates the record
# (the staleness stage requires the declared command to recreate metrics.json).
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
HERE="$(cd "$(dirname "$0")" && pwd)"
HARNESS="${HARNESS_ROOT:-/home/gabe/pi-research-lab/.lab/wt/gpu-sim-9jpn}"
python3 -m pytest -q "$HARNESS/tests/test_9jpn_cached_completeness.py" "$HARNESS/tests/test_9jpn_plant.py"
exec python3 "$HERE/gen_metrics.py"
