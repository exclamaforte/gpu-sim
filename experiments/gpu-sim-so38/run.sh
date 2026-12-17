#!/usr/bin/env bash
# gpu-sim-so38: the rank exit-status assertion, and the receipt that it can fail.
#
#   bash run.sh
#       Run experiments/gpu-sim-so38/verify_rc_assert.sh (it exercises the
#       7q3w.3 arm's OWN launcher + assertion lines with a stubbed rank), write
#       its transcript to output.log, and derive metrics.json from that
#       transcript.  ~1 s, CPU-only.
#
#   bash run.sh --measure
#       The artifact's measuring mode (measure.json): re-derive metrics.json
#       from the COMMITTED output.log (a pure function of committed bytes), so
#       the staleness stage sees the committed record reproduced.
#
#   bash run.sh --check
#       Re-run the verification into scratch and compare it with the committed
#       transcript BYTE for byte, then re-derive metrics.json into scratch and
#       compare it with the committed record; also assert the arm carries the
#       fixed lines and NOT the old absence predicates.  Never writes a tracked
#       file.
#
# WHY THE PREDICATE MATTERED: the arm launched rank1 as a backgrounded subshell
# under `set -e`, so a failing run_rank exited it BEFORE it wrote rank1.rc, and
# the assertion `[[ ! -e rank1.rc ]]` read that absence as "rank1 exited 0" --
# a crash read GREEN and a clean run read RED.  Both ranks now record their
# status unconditionally (`rc=0; run_rank N || rc=$?; echo ...`) and the
# assertions read the recorded code, printing it when they fail.
set -euo pipefail
# Pin BLAS/OMP thread pools (tests/test_pin_coverage.py): an unpinned pool
# oversubscribes the 2-core CPU budget this verification runs under.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# injp: NOTHING here asks git where the tree is. The staleness stage runs
# this mode in a COPY of the artifact (experiments/.c55k-<id>-<pid>/), and a
# root-derived EXP wrote the REAL record while the copy's never appeared.
# EXP is the COPY (this script's dir); ROOT is the tree it sits in -- the
# copy keeps the same depth, so ../.. is still src/ and include/.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
cd "$ROOT"
ARM="$ROOT/experiments/gpu-sim-7q3w.3/gpu_arm.sh"
B="$ROOT/.lab/tmp/so38"
MODE="${1:-run}"

fail() { echo "SO38 FAIL: $*" >&2; exit 1; }

assert_arm_shape() {
    # The record is about THESE lines; if the arm drifts, say so instead of
    # measuring a shape it no longer has.
    grep -Fq 'rc=0; run_rank 1 || rc=$?; echo "rank1 rc=$rc" > "$RUN/rank1.rc"' "$ARM" \
        || fail "the arm no longer records rank1's rc unconditionally"
    grep -Fq 'rc=0; run_rank 0 || rc=$?; echo "rank0 rc=$rc" > "$RUN/rank0.rc"' "$ARM" \
        || fail "the arm no longer records rank0's rc unconditionally"
    grep -Fq "chk \"grep -qx 'rank1 rc=0' '\$RUN/rank1.rc'\"" "$ARM" \
        || fail "the arm no longer asserts rank1's RECORDED code"
    if grep -Fq "[[ ! -e '\$RUN/rank1.rc' ]]" "$ARM" \
            || grep -Fq "[[ ! -e '\$RUN/rank0.rc' ]]" "$ARM"; then
        fail "the arm still carries an absence predicate"
    fi
}

case "$MODE" in
    run)
        mkdir -p "$B"
        bash "$EXP/verify_rc_assert.sh" > "$EXP/output.log" 2>&1 \
            || fail "verify_rc_assert.sh failed (see experiments/gpu-sim-so38/output.log)"
        python3 "$EXP/gen_metrics.py" --write
        assert_arm_shape
        python3 "$EXP/gen_metrics.py" --check
        ;;
    --measure)
        python3 "$EXP/gen_metrics.py" --write
        assert_arm_shape
        ;;
    --check)
        rm -rf "$B"
        mkdir -p "$B"
        bash "$EXP/verify_rc_assert.sh" > "$B/output.log" 2>&1 \
            || fail "verify_rc_assert.sh failed on replay (see $B/output.log)"
        cmp -s "$B/output.log" "$EXP/output.log" \
            || fail "experiments/gpu-sim-so38/output.log is not what the committed verification prints"
        python3 "$EXP/gen_metrics.py" --check "$B/metrics.json" >/dev/null
        cmp -s "$B/metrics.json" "$EXP/metrics.json" \
            || fail "experiments/gpu-sim-so38/metrics.json is not what the committed transcript derives"
        assert_arm_shape
        python3 "$EXP/gen_metrics.py" --check
        echo "SO38 CHECK OK: transcript and record reproduce; the arm asserts the RECORDED code"
        ;;
    *)
        echo "usage: $0 [run|--measure|--check]" >&2
        exit 2
        ;;
esac
