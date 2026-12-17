#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
# injp: the tree is derived from THIS script, never from git: a copy of the
# artifact (experiments/.c55k-<id>-<pid>/) resolves ../.. to the same tree.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CUDA_VISIBLE_DEVICES= python3 -m pytest tests/test_vmq2_inventory_base.py -q
