#!/usr/bin/env bash
# gpu-sim-kme7: the per-test budget for the append-only walk, measured.
#
# The subject is a BUDGET, so the evidence has to be a wall clock, not a claim. What this runs:
#   A  the budget table itself (floor vs measurement, the walk's own timeout, the default unchanged, every
#      override naming a real test) and its two plants: a genuine hang under a 2 s budget must FAIL and name
#      the budget in force, a fast test under the same 2 s budget must still PASS.
#   B  the walk test at this tip, unmodified, on the DEFAULT (300 s) budget being too small: it takes longer
#      than 300 s and PASSES, which is only possible because the override is in force. This is the number
#      the override was sized from, measured here rather than quoted. The exact seconds are recorded in
#      FINDINGS and the commit message, NOT here: a wall clock moves with host load, and a committed log
#      that changes on replay is the d2jc/o9et land-blocker.
#   C  the recorded real-budget plant: a stage that truly hangs, run at the budget the override puts in
#      force (1200 s), must die on the alarm and say so. It costs the full 1200 s, so it is measured ONCE,
#      committed as real_budget_plant.log, and this case re-reads it -- the gate does not pay 20 minutes
#      per land for a number that cannot change unless the budget does.
#   D  the walk is NOT cheaper: no row filter exists, the row count on disk is what the walk walks, and
#      nothing under scripts/ that runs the walk was touched by this branch.
set -uo pipefail
# the lab's five pins: without them a two-thread BLAS can turn a budget measurement into a scheduling
# accident, and tests/test_pin_coverage.py refuses an artifact run.sh that omits them
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
# gpu-sim-89mu: the caller's TMPDIR/TEMP/TMP may point INSIDE a work tree (the daemon's do), and the
# suite refuses that by name -- its error is what case A/B read as an empty pytest count. Take one
# proven outside every repository for every child (gpu-sim-r4pp).
TMP_OUT="$(python3 "$ROOT/scripts/gate_tmpdir.py")"
export TMPDIR="$TMP_OUT" TEMP="$TMP_OUT" TMP="$TMP_OUT"
cd "$ROOT" || exit 1
mkdir -p .lab/tmp
# WHICH LOG THIS RUN WRITES TO. Only the MEASURING mode may touch the committed output.log: the pre-submit
# runs this artifact CPU-side in VERIFY mode, and a verify run that rewrote a committed file left the tree
# dirty -- which made tests/test_p4dw_restore.py::test_dirty_check_refuses fail and refused the gate (measured
# at dd0e3a31: "restored 1 gate-dirtied tracked file(s): experiments/gpu-sim-kme7/output.log"). A verify run
# now logs to scratch and re-derives the record from THAT log, so it compares the record to a fresh run
# instead of to itself.
MODE="${1:-}"
if [ "$MODE" = "--measure" ]; then
  LOG="$HERE/output.log"
else
  LOG="$ROOT/.lab/tmp/kme7_verify_$$.log"; trap 'rm -f "$LOG"' EXIT
fi
exec > >(tee "$LOG") 2>&1
BUDGET=1200
OLD_BUDGET=300

echo "== A: the budget table, its floor, and its plants"
A="$(python3 -m pytest tests/test_kme7_per_test_budget.py -q -p no:cacheprovider 2>&1 | tail -1 | sed 's/ in [0-9.]*s.*$//')"
a_passed="${A%% *}"
budget_in_force="$(sed -n 's/^ *"test_stage_fails_on_induced_violation_and_leaves_no_worktree": \([0-9]*\),$/\1/p' conftest.py | head -1)"
default_budget="$(sed -n 's/^PER_TEST_BUDGET_S = \([0-9]*\)$/\1/p' conftest.py | head -1)"
echo "caseA=$A"
echo "budget_in_force=$budget_in_force"
echo "default_budget=$default_budget"

echo "== B: the walk test at this tip -- longer than the old 300 s budget, and passing"
t0=$(date +%s)
# GPUSIM_FULL_SUITE=1: the walk test is slow-marked, and the fast lane DESELECTS it -- without this
# the case measures 1 test and the budget claim is never exercised. The wall bound below covers it.
B="$(GPUSIM_FULL_SUITE=1 python3 -m pytest tests/test_e2lf_gate_append_only.py -q -p no:cacheprovider 2>&1 | tail -1 | sed 's/ in [0-9.]*s.*$//')"
t1=$(date +%s)
bwall=$((t1 - t0))
b_passed="${B%% *}"
b_under_budget=$([ "$bwall" -lt "$BUDGET" ] && echo 1 || echo 0)
echo "caseB=$B"
echo "caseB_under_budget=$b_under_budget"

echo "== C: the real-budget plant, recorded (1200 s of hang, measured once)"
P="$HERE/real_budget_plant.log"
plant_rc="$(sed -n 's/^rc=\([0-9]*\) .*/\1/p' "$P" | tail -1)"
plant_wall="$(sed -n 's/^rc=[0-9]* wall=\([0-9]*\)s$/\1/p' "$P" | tail -1)"
plant_names="$(grep -c "per-test wall budget ${BUDGET}s exceeded" "$P" || true)"
plant_marker="$(grep -c 'TEST TIMEOUT (infrastructure, not a product defect)' "$P" || true)"
plant_timeout_error="$(grep -c 'TimeoutError' "$P" || true)"
plant_ran_full=$([ "${plant_wall:-0}" -ge $((BUDGET - 5)) ] && echo 1 || echo 0)
# presence, not multiplicity: the marker is printed by the handler and echoed in the traceback, and
# 'TimeoutError' appears in the raise line, the traceback and pytest's summary.
plant_marker_ok=$([ "${plant_marker:-0}" -ge 1 ] && echo 1 || echo 0)
plant_timeout_ok=$([ "${plant_timeout_error:-0}" -ge 1 ] && echo 1 || echo 0)
echo "caseC_plant_rc=$plant_rc"
echo "caseC_plant_wall_s=$plant_wall"
echo "caseC_plant_names_budget=$plant_names"
echo "caseC_plant_marker_present=$plant_marker_ok"
echo "caseC_plant_failed_by_timeout_error=$plant_timeout_ok"

echo "== D: the walk is not cheaper -- no filter, same rows, walker untouched"
rows_on_disk="$(ls tests/fs2y_ledger.d/*.json 2>/dev/null | wc -l | tr -d ' ')"
walker_diff="$(git diff --name-only main...HEAD -- scripts/check_append_only.py scripts/run_append_only_stage.sh | wc -l | tr -d ' ')"
row_filter="$(cat scripts/run_append_only_stage.sh scripts/check_append_only.py | grep -cE -e '--(only|skip|sample|filter|limit)' || true)"
e2lf_diff="$(git diff --name-only main...HEAD -- tests/test_e2lf_gate_append_only.py | wc -l | tr -d ' ')"
echo "caseD_rows_on_disk=$rows_on_disk"
echo "caseD_walker_diff_lines=$walker_diff"
echo "caseD_row_filter_options=$row_filter"
echo "caseD_e2lf_test_diff_lines=$e2lf_diff"

fails=0
chk() { if [ "$1" = "$2" ]; then echo "ASSERT ok: $3"; else echo "ASSERT FAIL: $3 (got $1, want $2)"; fails=$((fails+1)); fi; }
chk "$a_passed" 6 "the budget table's own tests all ran"
chk "$budget_in_force" "$BUDGET" "the walk test's budget in force is the measured $BUDGET s"
chk "$default_budget" "$OLD_BUDGET" "every other test keeps the $OLD_BUDGET s default (no blanket raise)"
chk "$b_passed" 2 "the walk test passes at this tip, unmodified"
chk "$b_under_budget" 1 "with margin under the ${BUDGET} s budget"
chk "$plant_rc" 1 "the real-budget plant FAILED (a hang is not a pass)"
chk "$plant_ran_full" 1 "it ran the full budget (${plant_wall} s) before dying"
chk "$plant_names" 1 "and the alarm named the budget in force"
chk "$plant_marker_ok" 1 "and said it is infrastructure, not a product defect"
chk "$plant_timeout_ok" 1 "and the test failed with TimeoutError, not a silent exit"
chk "$walker_diff" 0 "the walker and the stage script are untouched by this branch"
chk "$e2lf_diff" 0 "the walk test itself is untouched"
chk "$row_filter" 0 "there is no row filter to skip, sample or limit the walk"
chk "$([ "${rows_on_disk:-0}" -ge 100 ] && echo 1 || echo 0)" 1 "the walk still walks every row on disk ($rows_on_disk)"
if [ "$fails" -ne 0 ]; then echo "KME7 RUN FAILED: $fails assertion(s)"; exit 1; fi
echo "KME7 RUN OK"
if [ "$MODE" = "--measure" ]; then python3 "$HERE/make_metrics.py" --write --log "$LOG"
else python3 "$HERE/make_metrics.py" --verify --log "$LOG"; fi
