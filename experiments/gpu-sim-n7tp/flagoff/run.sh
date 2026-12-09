#!/usr/bin/env bash
# gpu-sim-n7tp rework, item (3): the flag-OFF comparison harness.
#
# Four arms of ONE workload (9pa0's 1:1 run: 8 ranks, 1 MiB x 10 + 16 MiB x 3):
#
#   branch1  this tree's tip, GPUSIM_WIRE_ACCOUNTING absent
#   main1    main at MAIN_SHA in a disposable worktree, flag absent
#   main2    the SAME main tree again (run-to-run control)
#   branch2  this tree again (run-to-run control)
#
# The two repeat arms are the control that lets the record name which fields
# vary between two runs of the SAME code, instead of mistaking that variation
# for an effect of the flag.  The whole job runs under `setarch -R` (ASLR off)
# so that the only remaining run-to-run variation is clock/scheduling.
#
# Usage: flagoff/run.sh OUT_DIR
set -euo pipefail

OUT=${1:?usage: flagoff/run.sh OUT_DIR}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
MAIN_SHA=${MAIN_SHA:-a51c42df}
MAIN_SHA="$(git -C "$ROOT" rev-parse "$MAIN_SHA^{commit}")"
BRANCH_SHA="$(git -C "$ROOT" rev-parse HEAD)"
mkdir -p "$OUT"

export FLAGOFF_HERE="$HERE" FLAGOFF_OUT="$OUT"

echo "flagoff: root=$ROOT branch=$BRANCH_SHA main=$MAIN_SHA out=$OUT"

TREE="$ROOT" bash "$HERE/one.sh" "$OUT/branch1"

# main at MAIN_SHA, in the lab's disposable worktree (created under .lab/tmp and
# removed on every exit path; never a tree in $HOME).  Both main arms run
# inside that one tree so the second main arm reuses its builds.
bash "$ROOT/scripts/disposable_worktree.sh" --repo "$ROOT" --commit "$MAIN_SHA" -- \
    bash -c 'TREE="$PWD" bash "$FLAGOFF_HERE/one.sh" "$FLAGOFF_OUT/main1" && \
             TREE="$PWD" bash "$FLAGOFF_HERE/one.sh" "$FLAGOFF_OUT/main2"'

TREE="$ROOT" bash "$HERE/one.sh" "$OUT/branch2"

python3 "$HERE/compare.py" "$OUT" \
    --branch-sha "$BRANCH_SHA" --main-sha "$MAIN_SHA" | tee "$OUT/compare.log"
