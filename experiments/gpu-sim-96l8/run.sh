#!/usr/bin/env bash
# gpu-sim-96l8: a stale metrics.json must FAIL a check that re-executes the artifact's measuring mode.
#   run.sh            verify    run.sh --measure   the same, recorded into output.log + metrics.json
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WT="$(cd "$HERE/../.." && pwd)"
cd "$WT"
# gpu-sim-89mu: the caller's TMPDIR/TEMP/TMP may point INSIDE a work tree (the daemon's do), and the
# checker this artifact exercises refuses that by name. Ask the project's own chooser for one proven
# OUTSIDE every repository and hand it to every child, including pytest.
TMP_OUT="$(python3 scripts/gate_tmpdir.py)"
export TMPDIR="$TMP_OUT" TEMP="$TMP_OUT" TMP="$TMP_OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mode="${1:-}"
if [ "$mode" = "--measure" ]; then exec > >(tee "$HERE/output.log") 2>&1; fi
T=.lab/tmp/96l8
rm -rf "$T"; mkdir -p "$T"
FIXTURE=experiments/gpu-sim-96l8/fixture.sh

echo "== A: a DELIBERATELY STALE artifact -- committed 110 shards, this tree measures 112"
bash "$FIXTURE" "$T/stale" 110 112
set +e
A="$(python3 scripts/check_metrics_staleness.py --root "$T/stale" --base main~1 experiments/bead1 2>&1)"
rcA=$?
set -e
printf '%s\n' "$A" | grep -E '^(PASS|FAIL)' | head -2
echo "caseA_rc=$rcA"
echo "caseA_says_stale=$(printf '%s\n' "$A" | grep -c 'not what this tree measures' || true)"
echo "caseA_left_tree_clean=$(git -C "$T/stale" status --porcelain | wc -l | tr -d ' ')"

echo "== B: a MATCHING artifact -- committed 112, measures 112"
bash "$FIXTURE" "$T/good" 112 112
set +e
B="$(python3 scripts/check_metrics_staleness.py --root "$T/good" --base main~1 experiments/bead1 2>&1)"
rcB=$?
set -e
echo "caseB_rc=$rcB"
echo "caseB_says_matches=$(printf '%s\n' "$B" | grep -c 'matches a fresh measurement' || true)"

echo "== C: a branch that EDITS a record while declaring NO measuring mode -- the vacuous case, must FAIL"
# gpu-sim-j27s: a closed record with no measure.json is PINNED to its own land when the branch only
# edits siblings, so the refusal needs a branch that actually changes the record -- otherwise the
# fixture would be asserting the old rule, not the hazard.
bash "$FIXTURE" "$T/undeclared" 112 112 nodeclare touchrecord
set +e
C="$(python3 scripts/check_metrics_staleness.py --root "$T/undeclared" --base main~1 experiments/bead1 2>&1)"
rcC=$?
set -e
echo "caseC_rc=$rcC"
echo "caseC_says_no_declaration=$(printf '%s\n' "$C" | grep -c 'declares no measuring mode' || true)"

echo "== D: the stage is in the gate the pre-submit runs"
echo "caseD_stage_wired=$(grep -c 'check_metrics_staleness.py' scripts/gate.sh || true)"

echo "== E: the tests that pin all of it"
# PREREQUISITE, declared rather than assumed: conftest asserts libfakegpu.so matches its sources, so the
# tests cannot even collect in a fresh tree without the library. The gate's freshness stage does the same
# thing since gpu-sim-en2g; an artifact that needs it must build it, not inherit it.
make -q libfakegpu.so || make libfakegpu.so >/dev/null 2>&1
echo "caseE_prereq=$(python3 scripts/check_libfakegpu_fresh.py >/dev/null 2>&1 && echo fresh || echo stale)"
# NO "|| true": a collection failure used to be captured as an empty count and recorded as 0. The run is
# allowed to fail here, and the assertion below is what turns that into a failing artifact.
E_OUT="$(python3 -m pytest tests/test_96l8_metrics_staleness.py -q -p no:cacheprovider 2>&1 | tail -1 | sed 's/ in [0-9.]*s$//' || true)"
printf '%s\n' "$E_OUT"
echo "caseE_passed=$(printf '%s\n' "$E_OUT" | sed -n 's/^\([0-9]\+\) passed.*/\1/p' | head -1)"

fails=0
chk() { if [ "$1" = "$2" ]; then echo "ASSERT ok: $3"; else echo "ASSERT FAIL: $3 (got $1, want $2)"; fails=$((fails+1)); fi; }
chk "$rcA" 1 "a stale record FAILS"
chk "$(printf '%s\n' "$A" | grep -c 'not what this tree measures' || true)" 1 "and it says the committed record is not this tree's"
chk "$(git -C "$T/stale" status --porcelain | wc -l | tr -d ' ')" 0 "the failed check left no dirty tree"
chk "$rcB" 0 "a matching record passes"
chk "$rcC" 1 "a record edit with no declared measuring mode is a FAILURE, not a pass"
chk "$(printf '%s\n' "$E_OUT" | sed -n 's/^\([0-9]\+\) passed.*/\1/p' | head -1)" 8 "the tests that pin the checker actually ran (8 of them)"
chk "$(python3 scripts/check_libfakegpu_fresh.py >/dev/null 2>&1 && echo fresh || echo stale)" fresh "the prerequisite library is fresh in this tree"
if [ "$mode" = "--measure" ]; then python3 "$HERE/make_metrics.py" --write; else python3 "$HERE/make_metrics.py" --verify; fi
if [ "$fails" -ne 0 ]; then echo "96L8 RUN FAILED: $fails assertion(s)"; exit 1; fi
echo "96L8 RUN OK"
