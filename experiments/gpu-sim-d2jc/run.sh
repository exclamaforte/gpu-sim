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
A="$(python3 -m pytest "$T" -q -p no:cacheprovider 2>&1 | tail -1 || true)"; echo "caseA=$A"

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
D="$(python3 -m pytest "$T" -q -p no:cacheprovider 2>&1 | tail -1 || true)"; echo "caseD=$D"
git diff --stat -- "$T" | tail -1

if [ "$mode" = "--measure" ]; then python3 "$HERE/make_metrics.py" --write; else python3 "$HERE/make_metrics.py" --verify; fi
