#!/usr/bin/env bash
# gpu-sim-smhb: the GDR/dmabuf bridge, measured.
#
#   bash experiments/gpu-sim-smhb/run.sh              # transcript only (default)
#   bash experiments/gpu-sim-smhb/run.sh --measure    # + rewrite metrics.json
#
# The measuring mode is declared in measure.json and re-executed by
# scripts/check_metrics_staleness.py. The build+run recipe lives in arm.py, the
# same module tests/test_smhb_gdr_through_runtime.py uses: one copy, so the
# artifact cannot drift from the suite arm.
#
# THIS SCRIPT OWNS output.log: the transcript is written by the declared command
# itself (tee), not by a human redirect, so measure.json's "outputs" list is
# true and the checker's move-aside-then-recreate test can pass.
#
# CPU-ONLY: nothing here touches a device, so it never goes through gpqueue.
set -euo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # before the cd: $0 is relative to the caller's cwd
cd "$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
set -o pipefail
# gfs7m + the land-blocker rule: output.log is TRACKED, so its bytes must be a
# function of the code, not of this run. The probe prints heap addresses (mr=0x...),
# which change every execution; they are normalized here, at the only place that
# writes the transcript (tee), so a re-execution reproduces byte-identical output
# and a nested gate never sees 'worktree is dirty at start (output.log)'.
python3 "$EXP/arm.py" "$@" 2>&1 \
  | sed -E 's/0x[0-9a-fA-F]+/0x<addr>/g' \
  | tee "$EXP/output.log"
