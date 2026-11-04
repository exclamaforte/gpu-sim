#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BUILD="$ROOT/experiments/gpu-sim-u5r4/build_div_sizescale"
MEASURE="$ROOT/experiments/gpu-sim-8zqr/measure.py"
for r in 1 2 3; do
    OUT="$HERE/measured_power_r$r.jsonl"
    if [ -s "$OUT" ]; then
        echo "replicate r$r already present, skipping"
        continue
    fi
    "$ROOT/scripts/gpu_run.sh" 600s --log "$HERE/replicate$r.log" -- \
        python3 "$MEASURE" --build-dir "$BUILD" --out "$OUT"
done
echo "MEASURE_DONE"
