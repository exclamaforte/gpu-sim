#!/usr/bin/env bash
# gpu-sim-yc8k: ae2v's checker reports a post-fix tree instead of failing it.
#
#   bash run.sh
#       Run experiments/gpu-sim-yc8k/verify_postfix.sh (it drives ae2v's
#       check.py with run sets derived from the landed record, plus the
#       --out-names-the-record case), write its transcript to output.log, and
#       derive metrics.json from that transcript.  ~1 s, CPU-only.
#
#   bash run.sh --measure
#       The artifact's measuring mode (measure.json): re-derive metrics.json
#       from the COMMITTED output.log (a pure function of committed bytes), so
#       the staleness stage sees the committed record reproduced.
#
#   bash run.sh --check
#       Re-run the verification into scratch and compare it with the committed
#       transcript BYTE for byte, then re-derive metrics.json into scratch and
#       compare it with the committed record; also assert check.py still has the
#       POST-FIX report and NOT the retired legacy-agreement assertion.  Never
#       writes a tracked file.
#
# WHY THIS EXISTS: the branch carried the fix and three hand-run logs, but no
# record and no reproducible measurement -- the pre-submit refused it for the
# missing artifact set (run.sh/metrics.json/output.log/job.json). This script is
# the measuring mode; the record is derived, never hand-edited.
set -euo pipefail
# Pin BLAS/OMP thread pools (tests/test_pin_coverage.py): an unpinned pool
# oversubscribes the 2-core CPU budget this verification runs under.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# injp: EXP/ROOT come from THIS FILE, never git: --measure runs inside the
# staleness stage's copy, and a git-derived EXP would write the REAL record.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
B="$ROOT/.lab/tmp/yc8k"
MODE="${1:-run}"

fail() { echo "YC8K FAIL: $*" >&2; exit 1; }

assert_checker_shape() {
    # The record is about THESE lines; if check.py drifts, say so instead of
    # measuring a shape it no longer has.
    grep -Fq 'POST-FIX: the current tree no longer produces this record' \
        "$ROOT/experiments/gpu-sim-ae2v/check.py" \
        || fail "check.py no longer prints the POST-FIX report"
    grep -Fq 'not rewriting the landed record' \
        "$ROOT/experiments/gpu-sim-ae2v/check.py" \
        || fail "check.py no longer refuses to rewrite the record when --out names it"
    if grep -Fq 'problems.append(f"legacy/enforced agreement' \
            "$ROOT/experiments/gpu-sim-ae2v/check.py"; then
        fail "check.py still carries the retired legacy-agreement assertion"
    fi
}

case "$MODE" in
    run)
        mkdir -p "$B"
        bash "$EXP/verify_postfix.sh" > "$EXP/output.log" 2>&1 \
            || fail "verify_postfix.sh failed (see experiments/gpu-sim-yc8k/output.log)"
        python3 "$EXP/gen_metrics.py" --write
        assert_checker_shape
        python3 "$EXP/gen_metrics.py" --check
        ;;
    --measure)
        python3 "$EXP/gen_metrics.py" --write
        assert_checker_shape
        ;;
    --check)
        # The replay log lives OUTSIDE $B: verify_postfix.sh removes $B at its
        # start, so a redirect into it would be deleted mid-run (measured: the
        # first --check compared against a log that no longer existed).
        CL="$ROOT/.lab/tmp/yc8k-check"
        rm -rf "$CL"
        mkdir -p "$CL"
        bash "$EXP/verify_postfix.sh" > "$CL/output.log" 2>&1 \
            || fail "verify_postfix.sh failed on replay (see $CL/output.log)"
        cmp -s "$CL/output.log" "$EXP/output.log" \
            || fail "experiments/gpu-sim-yc8k/output.log is not what the committed verification prints"
        python3 "$EXP/gen_metrics.py" --check "$CL/metrics.json" >/dev/null
        cmp -s "$CL/metrics.json" "$EXP/metrics.json" \
            || fail "experiments/gpu-sim-yc8k/metrics.json is not what the committed transcript derives"
        assert_checker_shape
        python3 "$EXP/gen_metrics.py" --check
        ;;
    *)
        fail "unknown mode '$MODE' (use --measure or --check)"
        ;;
esac
