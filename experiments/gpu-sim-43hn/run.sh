#!/usr/bin/env bash
set -euo pipefail
# Pin BLAS/OpenMP to one thread (tests/test_pin_coverage.py): this is a measurement of
# the fabric calendar, and a multithreaded BLAS would move the timings under it.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(git rev-parse --show-toplevel)"
ROOT="$(pwd)"
EXP="$ROOT/experiments/gpu-sim-43hn"
SCRATCH="$ROOT/.lab/tmp/43hn_out"
mkdir -p "$SCRATCH"
make >/dev/null 2>&1
python3 "$EXP/collect_table.py" "$SCRATCH/contention_table.json"
diff -u "$EXP/contention_table.json" "$SCRATCH/contention_table.json"
echo "OK: contention table reproducible (72 rows)"
