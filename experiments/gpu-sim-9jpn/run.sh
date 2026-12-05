#!/usr/bin/env bash
# gpu-sim-9jpn: the fix lives in the harness, so this runs THAT branch's tests, then generates the record
# (the staleness stage requires the declared command to recreate metrics.json).
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
HERE="$(cd "$(dirname "$0")" && pwd)"
# The harness fix lives in /home/gabe/pi-research-lab on its own branch.  Point HARNESS_ROOT at a checkout of
# it; there is deliberately NO default, because a default would name a prunable worktree and an artifact may
# not cite one (measured: the pre-submit refused exactly that).
HARNESS="${HARNESS_ROOT:-}"
# The harness tests need a checkout of pi-research-lab carrying the 9jpn branch. WITHOUT one this script
# still reproduces the record (which is what the staleness stage requires of it); WITH HARNESS_ROOT it also
# runs the four arms that bind the fix.
if [[ -n "$HARNESS" ]]; then
    python3 -m pytest -q "$HARNESS/tests/test_9jpn_cached_completeness.py" "$HARNESS/tests/test_9jpn_plant.py"
else
    echo "note: HARNESS_ROOT unset -- skipping the harness arms, generating the record only"
fi
exec python3 "$HERE/gen_metrics.py"
