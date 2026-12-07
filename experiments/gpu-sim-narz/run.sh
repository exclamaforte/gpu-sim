#!/usr/bin/env bash
# gpu-sim-narz: re-derive the P0 measurement and every arm that holds the fix.
#
# CPU-only. The claim this record makes is "the plant survives its own land": the OLD
# checker is a COMMITTED FIXTURE (fixtures/check_gate_citations_old.py, from d3bdd141^),
# never `git show main:...`, so main containing the fix can no longer turn old and new
# into the same checker and invalidate the plant.
#
# Part 1 runs the arms that assert it (a real checkout is required for the last one: a
# git-archive copy has no object store, and that is exactly where the old defect hid).
# Part 2 writes metrics.json and prints WHICH bytes the old side is (git-free, so a
# reader without the repository can still check the record).
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=""
# The five BLAS/OpenMP pins every experiments/*/run.sh must carry (tests/test_pin_coverage.py).
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
python3 -m pytest tests/test_qseq_declared_command_reproduces.py -q
echo "--- the bytes the old side is ---"
python3 experiments/gpu-sim-narz/measure.py --write
