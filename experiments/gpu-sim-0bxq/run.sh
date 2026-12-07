#!/usr/bin/env bash
# gpu-sim-0bxq: measure the three-outcome provenance rule against a controlled store.
#
#   bash experiments/gpu-sim-0bxq/run.sh              # transcript
#   bash experiments/gpu-sim-0bxq/run.sh --measure    # + metrics.json (the declared mode)
#
# CPU-ONLY: it exercises scripts/check_gpu_spawns.py on synthetic artifact trees, so it never
# touches a device and never goes through gpqueue. output.log is written by THIS script (tee), so
# measure.json's declared outputs are actually produced by the declared command.
set -euo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
set -o pipefail
python3 "$EXP/arms.py" "$@" 2>&1 | tee "$EXP/output.log"
