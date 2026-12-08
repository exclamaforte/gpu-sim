#!/usr/bin/env bash
# gpu-sim-kk5b: reproduce the dirty-sync arms.
#
#   bash experiments/gpu-sim-kk5b/run.sh              # transcript (the gate's re-execution)
#   bash experiments/gpu-sim-kk5b/run.sh --measure    # + metrics.json (the declared mode)
#
# CPU-ONLY: pytest subprocesses over throwaway worktrees, no device and no queue.
# output.log is written by THIS script in the declared mode.
set -euo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [ "${1:-}" = "--measure" ]; then
  python3 "$EXP/arms.py" --measure 2>&1 | tee "$EXP/output.log"
else
  python3 "$EXP/arms.py"
fi
