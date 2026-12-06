#!/usr/bin/env bash
# gpu-sim-6ofy DEVICE driver -- runs INSIDE one gpqueue job (submit through scripts/gpu_run.sh).
#
# Measures the empty-kernel launch floor over a geometry curve of 9 grids x block 256, 5 sessions x
# 4 reps each, interleaved geometry-major. Writes the raw 20-trial series per run to
# $OUT/rows_residual.jsonl. Nothing is committed from here: the rows are inspected first, then
# copied byte-for-byte into experiments/gpu-sim-6ofy/rows_residual.jsonl.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${SIXOFY_OUT:-$ROOT/.lab/tmp/6ofy-gpu}"
mkdir -p "$OUT"
cd "$HERE"
echo "== gpu-sim-6ofy empty-launch floor: $(date -u +%Y-%m-%dT%H:%M:%SZ) =="
echo "== cwd=$PWD out=$OUT CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} =="
python3 ./measure_residual.py --out "$OUT/rows_residual.jsonl" \
    --build-dir "$OUT/build" --sessions "${SIXOFY_SESSIONS:-5}" --reps "${SIXOFY_REPS:-4}"
echo "== rows: $(wc -l < "$OUT/rows_residual.jsonl") lines =="
