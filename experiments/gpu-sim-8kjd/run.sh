#!/usr/bin/env bash
# gpu-sim-8kjd: reproduce the docs/model_facts.json drift measurement.
#
# THE CLAIM THIS ARM SUPPORTS, and nothing more: the full recompute disagrees
# with the committed artifact in a counted number of key paths, AND the check
# does NOT rewrite the artifact.  The second half is the bead: a drift check
# must fail naming the path, never leave the tracked file dirty (that is what
# forced a 'restore this file' decision in the first place).
#
# CPU-only: no GPU is touched, so this is not a gpqueue job (gpu_used false in
# job.json with the reason).  The full recompute costs ~3.5 min.
#
# Output goes OUTSIDE the tree (.lab/tmp/8kjd-<ts>/); capture.py copies one
# invocation's log to experiments/gpu-sim-8kjd/output.log.
set -euo pipefail

# One thread per numeric library (tests/test_pin_coverage.py).
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

ROOT=${GPU_SIM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
OUT=${OUT8KJD:-"$ROOT/.lab/tmp/8kjd-$(date +%Y%m%dT%H%M%S)"}
FACTS="$ROOT/docs/model_facts.json"
mkdir -p "$OUT"
# the capture IS this run's stdout: one file, so metrics is a function of the committed log
exec > >(tee "$OUT/run.log") 2>&1

fail() { echo "8KJD FAIL: $*"; exit 1; }
[[ -f "$FACTS" ]] || fail "missing $FACTS"

before=$(sha256sum "$FACTS" | cut -d' ' -f1)
t0=$(date +%s.%N)

set +e
python3 "$ROOT/scripts/check_docs_model_numbers.py" --full >"$OUT/drift.log" 2>&1
rc=$?
set -e

t1=$(date +%s.%N)
after=$(sha256sum "$FACTS" | cut -d' ' -f1)
wall=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}')
keys=$(sed -n 's/.* in \([0-9][0-9]*\) key path.*/\1/p' "$OUT/drift.log" | head -1)
listed=$(grep -cE '^  [A-Za-z0-9_]+(\.[A-Za-z0-9_]+| )' "$OUT/drift.log" || true)
dirty=$(git -C "$ROOT" status --porcelain -- docs/model_facts.json | wc -l | tr -d ' ')

echo "8KJD rc=$rc"
echo "8KJD drift_key_count=${keys:-unknown}"
echo "8KJD drift_keys_listed=$listed"
# the key names, sanitized and sorted, committed so provenance can point at them (the log line is enough
# to count them, not to read them)
sed -n '/differs from the facts this run produces/,/^$/p' "$OUT/drift.log" \
  | sed -n 's/^  \([A-Za-z0-9_].*[A-Za-z0-9_.]\)$/\1/p' | grep -v '^\.\.\.' | sort -u > "$ROOT/experiments/gpu-sim-8kjd/drift_keys.txt" || true
echo "8KJD drift_keys_committed=$(wc -l < "$ROOT/experiments/gpu-sim-8kjd/drift_keys.txt" | tr -d ' ')"
echo "8KJD facts_sha256_before=$before"
echo "8KJD facts_sha256_after=$after"
echo "8KJD artifact_unchanged=$([[ "$before" == "$after" ]] && echo yes || echo no)"
echo "8KJD tracked_file_dirty_lines=$dirty"
# No commit sha in the record: a rebase rewrites commit ids, and the pre-submit refuses an
# artifact citing an unreachable one -- measured on this bead, whose log recorded the pre-rebase
# tip and was refused after the rebase. The tree the numbers describe is the tree the log is
# committed in; provenance.md carries the history. (Even this comment may not spell such an id:
# the scanner reads committed files, not just logs.)
echo "OUT=$OUT"

fails=0
chk() { if eval "$1"; then echo "ASSERT ok: $2"; else echo "ASSERT FAIL: $2"; fails=$((fails+1)); fi; }
chk "[[ $rc -eq 1 ]]" "the full recompute FAILS against the committed artifact (rc=$rc)"
chk "grep -q 'differs from the facts this run produces' '$OUT/drift.log'" \
    "the failure names the drift, not an unrelated error"
chk "[[ -n '${keys:-}' && ${keys:-0} -gt 0 ]]" \
    "the drift is counted in key paths (${keys:-unknown})"
chk "[[ '$before' == '$after' ]]" "the check did not rewrite docs/model_facts.json"
chk "[[ '$dirty' -eq 0 ]]" "the tracked file is not left dirty (the bead's defect)"

printf '{"rc":%d,"drift_key_count":%s,"drift_keys_listed":%s,"facts_sha256_before":"%s","facts_sha256_after":"%s","artifact_unchanged":%s,"tracked_file_dirty_lines":%s}\n' \
    "$rc" "${keys:-0}" "$listed" "$before" "$after" \
    "$([[ "$before" == "$after" ]] && echo true || echo false)" "$dirty" \
    >"$OUT/summary.json"

echo
if (( fails )); then
    echo "8KJD verdict=failed"
    echo "8KJD RUN FAILED: $fails assertion(s); artifacts kept at $OUT"
    exit 1
fi
echo "8KJD verdict=ok"
echo "8KJD RUN OK: full recompute reports $keys drifted key paths and does NOT rewrite the artifact"
echo "OUT=$OUT"
