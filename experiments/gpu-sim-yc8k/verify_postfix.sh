#!/usr/bin/env bash
# gpu-sim-yc8k: the ae2v checker must REPORT a post-fix tree, not fail it.
#
# Drives experiments/gpu-sim-ae2v/check.py with run sets DERIVED FROM THE LANDED
# RECORD (its `runs` and its `d1` spec), so this verification needs no scratch
# inputs from another bead's run:
#
#   recorded        the record's own numbers -> the ordinary path (post_fix False)
#   postfix         the same cells with enforced_s moved 2% (what a post-fix tree
#                   produces) -> POST-FIX, rc 0, no invented problems
#   record_target   --out names the landed record -> "not rewriting the landed
#                   record", rc 0, bytes unchanged
#
# Prints one stable summary line per case plus the record's sha256 before/after.
# No clock, no pid, no scratch path: the transcript is a function of committed
# bytes, and gen_metrics.py turns it into metrics.json (refusing on any miss).
set -euo pipefail
# Pin BLAS/OMP thread pools (tests/test_pin_coverage.py): an unpinned pool
# oversubscribes the 2-core CPU budget this verification runs under.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
cd "$ROOT"
CHECK="$ROOT/experiments/gpu-sim-ae2v/check.py"
RECORD="$ROOT/experiments/gpu-sim-ae2v/metrics.json"
B="$ROOT/.lab/tmp/yc8k"

fail() { echo "YC8K FAIL: $*" >&2; exit 1; }
POST_FIX_PREFIX='POST-FIX: the current tree no longer produces this record'

# The checker this record is ABOUT. A drift here means the verification is
# exercising a shape check.py no longer has.
grep -Fq 'POST-FIX: the current tree no longer produces this record' "$CHECK" \
    || fail "check.py no longer prints the POST-FIX report"
grep -Fq 'not rewriting the landed record' "$CHECK" \
    || fail "check.py no longer refuses to rewrite the record when --out names it"
if grep -Fq 'problems.append(f"legacy/enforced agreement' "$CHECK"; then
    fail "check.py still carries the retired legacy-agreement assertion"
fi

rm -rf "$B"
mkdir -p "$B"

sha_before=$(sha256sum "$RECORD" | cut -d' ' -f1)
echo "record sha256: $sha_before"

python3 - "$RECORD" "$B" <<'PY'
import json
import sys
from pathlib import Path

rec, out = Path(sys.argv[1]), Path(sys.argv[2])
doc = json.loads(rec.read_text())
(out / "runs-recorded.jsonl").write_text(
    "\n".join(json.dumps(r) for r in doc["runs"]) + "\n")
post = []
for r in doc["runs"]:
    cell = dict(r)
    cell["enforced_s"] = r["enforced_s"] * 1.02   # what a post-fix tree produces
    post.append(cell)
(out / "runs-postfix.jsonl").write_text(
    "\n".join(json.dumps(r) for r in post) + "\n")
(out / "spec.json").write_text(json.dumps(doc["d1"]))
PY

field() {  # field <json> <key>: one scalar out of the checker's --out file
    python3 -c 'import json,sys; v=json.load(open(sys.argv[1]))[sys.argv[2]]; print(v)' "$1" "$2"
}

run_case() {  # run_case <name> <runs.jsonl> <out.json>
    local name="$1" runs="$2" out="$3" rc
    set +e
    python3 "$CHECK" --runs "$B/$runs" --spec "$B/spec.json" --out "$B/$out" \
        > "$B/$name.stdout" 2> "$B/$name.stderr"
    rc=$?
    set -e
    [ "$rc" = 0 ] || { echo "YC8K FAIL: $name exited $rc" >&2; cat "$B/$name.stderr" >&2; exit 1; }
    local first post_fix ok problems superseded
    first=$(head -1 "$B/$name.stdout")
    post_fix=$(field "$B/$out" post_fix)
    ok=$(field "$B/$out" ok)
    problems=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["problems"]))' "$B/$out")
    superseded=$(python3 -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["superseded_by"]))' "$B/$out")
    local verdict=json-doc
    [[ "$first" == "$POST_FIX_PREFIX"* ]] && verdict=POST-FIX
    echo "$name: rc=$rc post_fix=$post_fix ok=$ok problems=$problems verdict=$verdict superseded=$superseded"
}

run_case recorded runs-recorded.jsonl recorded.json
run_case postfix runs-postfix.jsonl postfix.json

# --out naming the landed record: the checker must refuse to rewrite it.
set +e
python3 "$CHECK" --runs "$B/runs-postfix.jsonl" --spec "$B/spec.json" --out "$RECORD" \
    > "$B/record_target.stdout" 2> "$B/record_target.stderr"
rc=$?
set -e
[ "$rc" = 0 ] || { echo "YC8K FAIL: record_target exited $rc" >&2; cat "$B/record_target.stderr" >&2; exit 1; }
grep -Fq 'not rewriting the landed record' "$B/record_target.stdout" \
    || fail "--out naming the record did not refuse to rewrite it"
echo "record_target: rc=$rc not_rewriting=yes"

sha_after=$(sha256sum "$RECORD" | cut -d' ' -f1)
[ "$sha_before" = "$sha_after" ] || fail "the landed record CHANGED: $sha_before -> $sha_after"
echo "record sha256 after: $sha_after unchanged=yes"
