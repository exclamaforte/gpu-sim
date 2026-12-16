#!/usr/bin/env bash
# gpu-sim-vxle: the reviewed env-sensitive list declares the workspace test.
#
# THE COST ARM IS MEASURED WITH THE GATE'S OWN CODE. verify_gate_map.py imports
# the executing lab.py and calls exactly the two functions the gate decides
# with -- reviewed_environment_sensitive_map(main's copy of the list) and
# suite_new_failure_ids() -- against a `git clone --shared --no-checkout` whose
# refs/heads/main is either 7c6528cf (pre-vxle: the list did not exist, both id
# spellings are candidates) or this branch's HEAD (both spellings mapped, zero
# candidates). It is not a parse of our own: a re-implementation could agree
# with itself while disagreeing with the gate.
#
# Then the list's own shape (the entry, its kind, its dated window) and the two
# CPU suites on this clean tree. No clock, no pid, no scratch path in the
# transcript: every printed number is derived from the code.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
cd "$ROOT"
LIST="$ROOT/tests/environment_sensitive_ids.txt"
B="$ROOT/.lab/tmp/vxle"

fail() { echo "VXLE FAIL: $*" >&2; exit 1; }

[ -f "$LIST" ] || fail "tests/environment_sensitive_ids.txt is missing"
rm -rf "$B"; mkdir -p "$B"

# The suite refuses a TMPDIR inside any work tree (gpu-sim-89mu), and the
# record must not depend on the ambient one. The repo's own helper answers
# exactly this question (it strips GIT_CEILING_DIRECTORIES, which is how the
# daemon's .lab/tmp looks "outside" git to a naive check); the path is not
# printed, so it is not part of the transcript.
VTMP="$(python3 "$PWD/scripts/gate_tmpdir.py")" \
    || fail "no temp dir outside every work tree (scripts/gate_tmpdir.py failed)"
export TMPDIR="$VTMP" TEMP="$VTMP" TMP="$VTMP"

# AC 4, the cost arm: pre/post candidate counts from the gate's own functions.
python3 "$EXP/verify_gate_map.py"

# The list's own shape: the entry parses, is dated, and stays current.
grep -q '^test_94pp_read_only_integration\.test_read_only_mode_is_not_refused_in_the_integration_tree[[:space:]]\+location-dependent' \
    "$LIST" || fail "the workspace test is not declared location-dependent"
grep -q '(2026-12-12)' "$LIST" || fail "the entry carries no dated window"
echo "reviewed-window: $(python3 -c '
import re,sys
for line in open(sys.argv[1]):
    if line.startswith("test_94pp"):
        print(re.search(r"\((\d{4}-\d{2}-\d{2})\)", line).group(1))
        break
' "$LIST")"

# The counts, not the wall clock: a transcript with timings cannot reproduce.
# The summary line is found by its shape, not by position: the conftest prints
# its own banner after pytest's summary, so `tail -1` is an empty line.
run_pytest_line() { # $1 label, $2 test path
    local out
    out=$(python3 -m pytest -q "$2" 2>&1 | grep -E '^[0-9]+ (passed|failed|error)' | tail -1) \
        || fail "$1: pytest produced no summary line for $2"
    echo "$1: ${out% in *}"
}
run_pytest_line guard tests/test_vxle_env_sensitive_ids.py
run_pytest_line workspace-test tests/test_94pp_read_only_integration.py
