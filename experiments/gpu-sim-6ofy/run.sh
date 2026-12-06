#!/usr/bin/env bash
# gpu-sim-6ofy: reproduce this artifact's record from committed bytes. No device, no clock, no
# network: the only measured input is the rows file the gpqueue job produced (cited in job.json).
#
#   run.sh --measure   regenerate metrics.json in place (the declared measuring mode)
#   run.sh --verify    re-derive in memory and compare with the committed bytes (default)
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
# scratch inside the repo: /tmp is a quota-limited tmpfs (gpu-sim-u6j5)
mkdir -p "$ROOT/.lab/tmp/6ofy-tmp"
export TMPDIR="$ROOT/.lab/tmp/6ofy-tmp"
export CUDA_VISIBLE_DEVICES=""
cd "$HERE"
case "${1:---verify}" in
  --measure) python3 ./gen_metrics.py --write ;;
  --verify)  python3 ./gen_metrics.py --check ;;
  *) echo "usage: run.sh [--measure|--verify]" >&2; exit 2 ;;
esac
