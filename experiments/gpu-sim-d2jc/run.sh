#!/usr/bin/env bash
# gpu-sim-d2jc: the rb66 plant must fail the bound test by ASSERTION, not by an exception.
#   run.sh            verify    run.sh --measure   the same, recorded into output.log + metrics.json
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WT="$(cd "$HERE/../.." && pwd)"
cd "$WT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mode="${1:-}"
if [ "$mode" = "--measure" ]; then exec > >(tee "$HERE/output.log") 2>&1; fi
T=tests/test_safe_git_add.py
cp -f "$T" .lab/tmp/d2jc_test.bak
restore() { cp -f .lab/tmp/d2jc_test.bak "$T"; }
trap restore EXIT

echo "== A: unmutated -- the whole file passes, including the new fixture test"
A="$(python3 -m pytest "$T" -q -p no:cacheprovider 2>&1 | tail -1 | sed 's/ in [0-9.]*s$//' || true)"
A="${A:-<no summary line>}"
echo "caseA=$A"
caseA_passed="$(printf '%s\n' "$A" | sed -n 's/^\([0-9]\+\) passed.*/\1/p')"
echo "caseA_passed=${caseA_passed:-0}"

echo "== B: the PLANT (init -q, no explicit branch) -- the bound test must fail by ASSERTION"
python3 - <<'PY'
import importlib.util as u
s = u.spec_from_file_location("m", "scripts/fs2y_mutations.d/rb66_ambient_init.py")
m = u.module_from_spec(s); s.loader.exec_module(m); m.apply(".")
PY
B="$(python3 -m pytest "$T" -q -p no:cacheprovider -k names_master 2>&1 || true)"
echo "caseB_assertion=$(printf '%s\n' "$B" | grep -c 'assert False is True' || true)"
echo "caseB_assertion_error=$(printf '%s\n' "$B" | grep -c 'AssertionError' || true)"
echo "caseB_exception_failures=$(printf '%s\n' "$B" | grep -cE '^(ERROR|FAILED).*(CalledProcessError|Exception)' || true)"
printf '%s\n' "$B" | grep -E '^E ' | head -2
restore

echo "== C: the PRE-FIX plant shape (init -b main) -- how the row used to fail"
sed -i 's|git(self.repo, "init", "-q", "-b", "master")|git(self.repo, "init", "-q", "-b", "main")|' "$T"
C="$(python3 -m pytest "$T" -q -p no:cacheprovider 2>&1 || true)"
echo "caseC_failed=$(printf '%s\n' "$C" | tail -1 | sed -n 's/^\([0-9]\+\) failed.*/\1/p' | sed 's/^$/0/')"
echo "caseC_calledprocess=$(printf '%s\n' "$C" | grep -c 'CalledProcessError' || true)"
echo "caseC_assertion=$(printf '%s\n' "$C" | grep -c 'AssertionError' || true)"
restore

echo "== D: restored -- the file passes again, so the measurement left nothing behind"
# pytest's summary carries a duration; strip it so the captured log is a function of the tree.
D="$(python3 -m pytest "$T" -q -p no:cacheprovider 2>&1 | tail -1 | sed 's/ in [0-9.]*s$//' || true)"
D="${D:-<no summary line: the run did not complete>}"
echo "caseD=$D"
caseD_passed="$(printf '%s\n' "$D" | sed -n 's/^\([0-9]\+\) passed.*/\1/p')"
caseD_failed="$(printf '%s\n' "$D" | sed -n 's/.*\([0-9]\+\) failed.*/\1/p' | head -1)"
echo "caseD_passed=${caseD_passed:-0}"
echo "caseD_failed=${caseD_failed:-0}"
# a REAL empty diff, not a substring: the restored file must be byte-identical to the committed one
restore_diff="$(git diff --name-only -- "$T")"
echo "restore_diff=${restore_diff:-<clean>}"
echo "restore_clean=$([ -z "$restore_diff" ] && echo 1 || echo 0)"

fails=0
chk() { if [ "$1" = "$2" ]; then echo "ASSERT ok: $3"; else echo "ASSERT FAIL: $3 (got $1, want $2)"; fails=$((fails+1)); fi; }
chk "${caseD_passed:-0}" "${caseA_passed:-0}" "restored run passes as many tests as the unmutated one"
chk "${caseD_failed:-0}" 0 "and none fail"
chk "$([ -z "$restore_diff" ] && echo 1 || echo 0)" 1 "the restored tree is byte-identical (empty git diff)"
if [ "${fails:-0}" -ne 0 ]; then echo "D2JC RUN FAILED: $fails assertion(s)"; exit 1; fi
if [ "$mode" = "--measure" ]; then python3 "$HERE/make_metrics.py" --write; else python3 "$HERE/make_metrics.py" --verify; fi
