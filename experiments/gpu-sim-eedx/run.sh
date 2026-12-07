#!/usr/bin/env bash
# gpu-sim-eedx: reproduce the append-only registry's five arms.
#
#   bash experiments/gpu-sim-eedx/run.sh              # transcript (the gate's re-execution)
#   bash experiments/gpu-sim-eedx/run.sh --measure    # + metrics.json (the declared mode)
#
# CPU-ONLY: pytest subprocesses against a throwaway registry, no device and no queue.
# output.log is written by THIS script in the declared mode, so the file measure.json
# lists as generated is produced by the command it declares.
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
