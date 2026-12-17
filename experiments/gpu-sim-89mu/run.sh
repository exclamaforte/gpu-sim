#!/usr/bin/env bash
# gpu-sim-89mu: reproduce the three isolation arms and the plant.
#
#   bash experiments/gpu-sim-89mu/run.sh              # transcript (the gate's re-execution)
#   bash experiments/gpu-sim-89mu/run.sh --measure    # + metrics.json (the declared mode)
#
# CPU-ONLY: pytest subprocesses and file copies, no device and no queue. The arms run under a
# scratch dir chosen and PROVEN by scripts/gate_tmpdir.py, never the ambient TMPDIR (the daemon
# sets it inside the repo, which is the defect). The plant mutates a THROWAWAY copy only.
# output.log is written by THIS script in the declared mode, so the file measure.json lists as
# generated is produced by the command it declares.
set -euo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# injp: NOTHING here asks git where the tree is. The staleness stage runs
# this mode in a COPY of the artifact (experiments/.c55k-<id>-<pid>/), and a
# root-derived EXP wrote the REAL record while the copy's never appeared.
# EXP is the COPY (this script's dir); ROOT is the tree it sits in -- the
# copy keeps the same depth, so ../.. is still src/ and include/.
ROOT="$(cd "$EXP/../.." && pwd)"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [ "${1:-}" = "--measure" ]; then
  python3 "$EXP/arms.py" --measure 2>&1 | tee "$EXP/output.log"
else
  python3 "$EXP/arms.py"
fi
