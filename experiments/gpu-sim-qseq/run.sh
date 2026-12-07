#!/usr/bin/env bash
# gpu-sim-qseq: reproduce the plant and run every arm of the rule.
# CPU-only. Writes its fixture repo OUTSIDE every repository (plants.py picks the
# scratch base: $QSEQ_OUT, else TMPDIR, its parent, or $HOME/.cache -- the first that
# is not inside a repo). It must NOT default to .lab/tmp: the fixture runs `git init`
# and moves branches, and a scratch repo INSIDE the repository is how gpu-sim-qnz9
# force-moved real main (417a7df2 -> 5c147020, author "plant") and deleted 6126 files
# of it from disk. $QSEQ_OUT still overrides, and the guard REFUSES an in-repo value.
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=""
# The five BLAS/OpenMP pins every experiments/*/run.sh must carry (tests/test_pin_coverage.py).
# They are not decoration: the arms below compare git ref sets and file bytes, and an unpinned
# BLAS thread count changes temp-file ordering under load, which is exactly the kind of
# environment-dependent difference this branch exists to stop blaming on the code.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
python3 experiments/gpu-sim-qseq/plants.py --write
python3 -m pytest tests/test_qseq_delta_claim.py tests/test_check_gate_citations.py \
    tests/test_dliz_gate_citations.py -q
echo "--- the checker on this tree (what the gate stage reports) ---"
python3 scripts/check_gate_citations.py | tail -1
