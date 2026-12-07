#!/usr/bin/env bash
# gpu-sim-gzct: the record's measuring mode. CPU only, no device, no clock.
#   run.sh --measure   re-derive the four consumers' admission counts (BEFORE from their committed
#                      records, AFTER from their own entry points) and write metrics.json + output.log
#   run.sh --verify    re-derive in memory and compare with the committed bytes (default)
set -euo pipefail
# the five BLAS/OpenMP pins every experiments/*/run.sh must carry (tests/test_pin_coverage.py)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
mkdir -p "$ROOT/.lab/tmp/gzct"
export TMPDIR="$ROOT/.lab/tmp/gzct"
cd "$HERE"
case "${1:---verify}" in
  --measure) python3 ./gen_metrics.py --write | sed "s|$ROOT|<repo>|g" | tee output.log ;;
  --verify)  python3 ./gen_metrics.py --check ;;
  *) echo "usage: run.sh [--measure|--verify]" >&2; exit 2 ;;
esac
