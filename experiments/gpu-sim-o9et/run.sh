#!/usr/bin/env bash
# gpu-sim-o9et: a build that fails through a SHELL HELPER must be named a BUILD error, not a bite.
#   run.sh            verify    run.sh --measure   the same, recorded into output.log + metrics.json
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WT="$(cd "$HERE/../.." && pwd)"
cd "$WT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mode="${1:-}"
if [ "$mode" = "--measure" ]; then exec > >(tee "$HERE/output.log") 2>&1; fi
S=.lab/tmp/o9et
rm -rf "$S"; mkdir -p "$S"

echo "== A: a REAL pytest run whose build helper (bash build.sh) fails, compiler stderr discarded"
cat > "$S/build.sh" <<'SH'
#!/usr/bin/env bash
# the compiler's own words are thrown away on purpose: this is the case where no source diagnostic
# reaches pytest's captured output, so the classifier has only the COMMAND to go on.
gcc -c broken.c 2>/dev/null
SH
printf 'int x = ;\n' > "$S/broken.c"
cat > "$S/test_build_via_helper.py" <<'PY'
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def test_the_helper_builds():
    # check=True on purpose: this is the shape the bead measured -- the helper raises
    # CalledProcessError, pytest prints the COMMAND, and the classifier has only that to go on.
    subprocess.run(["bash", str(HERE / "build.sh")], capture_output=True, text=True, check=True)
PY
LOG="$WT/$S/pytest.log"
set +e
# --rootdir/--confcutdir/-c /dev/null: the scratch tree lives INSIDE the repo, so without them pytest
# would collect the repo's own conftest and gate fixtures, and this fixture would test the harness
# instead of the classifier.
SCRATCH="$WT/$S"
( cd "$S" && python3 -m pytest test_build_via_helper.py -q -p no:cacheprovider \
    --rootdir="$SCRATCH" --confcutdir="$SCRATCH" -c /dev/null > "$LOG" 2>&1 )
set -e
CLASSIFY='import sys, importlib.util as u
s = u.spec_from_file_location("pv", "scripts/plant_verify.py"); pv = u.module_from_spec(s); s.loader.exec_module(pv)
class R: pass
r = R(); r.returncode = 1; r.stdout = open(sys.argv[1]).read(); r.stderr = ""
print(pv.non_assertion_failure(r) or "NOT NAMED")'
A="$(python3 -c "$CLASSIFY" "$LOG")"
echo "caseA_classified=$A"
echo "caseA_is_build_error=$(case "$A" in *"BUILD error"*) echo 1;; *) echo 0;; esac)"
echo "caseA_pytest_failed=$(grep -c '1 failed' "$LOG" || true)"
echo "caseA_had_no_diagnostic=$(grep -cE 'broken\.c:[0-9]+:[0-9]+: error' "$LOG" || true)"

echo "== B: the PRE-FIX classifier (shell helpers not classified) -- same output, counted as a bite"
python3 - <<'PY'
import importlib.util as u
s = u.spec_from_file_location("m", "scripts/fs2y_mutations.d/o9et_shell_build.py")
m = u.module_from_spec(s); s.loader.exec_module(m)
backup, path = m.apply(".")
open(".lab/tmp/o9et/pre_fix_backup.py", "w").write(backup)
PY
B="$(python3 -c "$CLASSIFY" "$LOG")"
python3 -c "
import shutil; shutil.copy('.lab/tmp/o9et/pre_fix_backup.py', 'scripts/plant_verify.py')"
echo "caseB_classified=$B"
echo "caseB_is_named=$(case "$B" in "NOT NAMED") echo 0;; *) echo 1;; esac)"
echo "caseB_restored=$(python3 -c "import re;print(1 if 'or _shell_mediated_build(text)' in open('scripts/plant_verify.py').read() else 0)")"

echo "== C: the negative shapes stay negative (fixture git, shell-mediated test runner)"
NEG='import importlib.util as u
s = u.spec_from_file_location("pv", "scripts/plant_verify.py"); pv = u.module_from_spec(s); s.loader.exec_module(pv)
class R: pass
def cpe(argv):
    r = R(); r.returncode = 1; r.stderr = ""
    r.stdout = "E       subprocess.CalledProcessError: Command " + chr(39) + str([str(a) for a in argv]) + chr(39) + " returned non-zero exit status 1." + chr(10)
    return pv.non_assertion_failure(r) or "NOT NAMED"
print("git:", cpe(["git", "checkout", "master"]))
print("runner:", cpe(["bash", "run_tests.sh"]))'
python3 -c "$NEG" | tee "$S/neg.txt"
echo "caseC_git_unnamed=$(grep -c '^git: NOT NAMED' "$S/neg.txt" || true)"
echo "caseC_runner_unnamed=$(grep -c '^runner: NOT NAMED' "$S/neg.txt" || true)"

echo "== D: the classifier tests (o9et's six shapes + s2vc's four)"
D_OUT="$(python3 -m pytest tests/test_o9et_shell_mediated_build.py tests/test_s2vc_plant_build_errors.py -q -p no:cacheprovider 2>&1 | tail -1 || true)"
# the summary is printed WITHOUT pytest's duration: '12 passed in 0.25s' changes on every replay, which
# makes the committed log an environment leak and (since this artifact declares measure.json) leaves the
# worktree dirty under the 96l8 staleness stage.
D_LINE="$(printf '%s\n' "$D_OUT" | sed 's/ in [0-9.]*s$//')"
printf '%s\n' "$D_LINE"
echo "caseD_passed=$(printf '%s\n' "$D_LINE" | sed -n 's/^\([0-9]\+\) passed.*/\1/p' | head -1)"

fails=0
chk() { if [ "$1" = "$2" ]; then echo "ASSERT ok: $3"; else echo "ASSERT FAIL: $3 (got $1, want $2)"; fails=$((fails+1)); fi; }
chk "$(case "$A" in *"BUILD error"*) echo 1;; *) echo 0;; esac)" 1 "a shell-mediated build failure is NAMED"
chk "$(grep -c '1 failed' "$LOG" || true)" 1 "and the real pytest run failed (the fixture reached the bound test)"
chk "$(grep -cE 'broken\.c:[0-9]+:[0-9]+: error' "$LOG" || true)" 0 "with no compiler diagnostic in the captured output"
chk "$(case "$B" in "NOT NAMED") echo 0;; *) echo 1;; esac)" 0 "PRE-FIX it was unclassified -- i.e. counted as a bite"
chk "$(grep -c '^git: NOT NAMED' "$S/neg.txt" || true)" 1 "a fixture's git failure stays unnamed"
chk "$(grep -c '^runner: NOT NAMED' "$S/neg.txt" || true)" 1 "a shell-mediated test runner stays unnamed"
chk "$(printf '%s\n' "$D_LINE" | sed -n 's/^\([0-9]\+\) passed.*/\1/p' | head -1)" 12 "the classifier tests all ran and passed (case D is gated, not just recorded)"
if [ "$mode" = "--measure" ]; then python3 "$HERE/make_metrics.py" --write; else python3 "$HERE/make_metrics.py" --verify; fi
if [ "$fails" -ne 0 ]; then echo "O9ET RUN FAILED: $fails assertion(s)"; exit 1; fi
echo "O9ET RUN OK"
