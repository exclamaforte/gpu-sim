#!/usr/bin/env bash
# gpu-sim-fl42: the record's measuring mode. CPU only, no device, no clock.
#   run.sh --measure   re-derive 4r9k's thresholds/admissions and the AC3 counts from committed rows
#                      through measure.nearest_residual(size); write metrics.json + output.log
#   run.sh --verify    re-derive in memory and compare metrics.json + output.log (default; --check is an alias)
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
mkdir -p "$ROOT/.lab/tmp/fl42"
export TMPDIR="$ROOT/.lab/tmp/fl42"
cd "$HERE"
case "${1:---verify}" in
  --measure)
      python3 ./gen_metrics.py --write | sed "s|$ROOT|<repo>|g" | tee output.log
      ;;
  --verify|--check)
      python3 ./gen_metrics.py --check
      ;;
  *) echo "usage: run.sh [--measure|--verify|--check]" >&2; exit 2 ;;
esac
