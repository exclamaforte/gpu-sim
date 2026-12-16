#!/usr/bin/env bash
# gpu-sim-a225: the qlac SUITE.md record is checked against its own operands.
#
#   bash run.sh              run the verification, write output.log, derive metrics.json
#   bash run.sh --measure    re-derive metrics.json from the COMMITTED output.log
#   bash run.sh --check      re-run into scratch, byte-compare transcript and metrics
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# injp: EXP/ROOT come from THIS FILE, never git: --measure runs inside the
# staleness stage's copy, and a git-derived EXP would write the REAL record.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
CL="$ROOT/.lab/tmp/a225-check"
MODE="${1:-run}"
fail() { echo "A225 FAIL: $*" >&2; exit 1; }

case "$MODE" in
    run)
        mkdir -p "$ROOT/.lab/tmp/a225"
        python3 "$EXP/verify_suite_record.py" > "$EXP/output.log" 2>&1 \
            || fail "verify_suite_record.py failed (see experiments/gpu-sim-a225/output.log)"
        python3 "$EXP/verify_suite_record.py" --write
        python3 "$EXP/verify_suite_record.py" --check "$CL/metrics.json"
        ;;
    --measure)
        python3 "$EXP/verify_suite_record.py" --write
        ;;
    --check)
        rm -rf "$CL"; mkdir -p "$CL"
        python3 "$EXP/verify_suite_record.py" > "$CL/output.log" 2>&1 \
            || fail "verify_suite_record.py failed on replay (see $CL/output.log)"
        cmp -s "$CL/output.log" "$EXP/output.log" \
            || fail "experiments/gpu-sim-a225/output.log is not what the committed checker prints"
        python3 "$EXP/verify_suite_record.py" --check "$CL/metrics.json" >/dev/null
        cmp -s "$CL/metrics.json" "$EXP/metrics.json" \
            || fail "experiments/gpu-sim-a225/metrics.json is not what the committed document derives"
        ;;
    *) fail "unknown mode '$MODE' (use --measure or --check)" ;;
esac
