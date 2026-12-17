#!/usr/bin/env bash
# gpu-sim-1fl2: the fabric-band paragraph quotes the landed bbx5 record.
#
#   bash run.sh              run the verification, write output.log, derive metrics.json
#   bash run.sh --measure    re-derive metrics.json from the COMMITTED output.log
#   bash run.sh --check      re-run into scratch, byte-compare transcript and metrics
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# injp: EXP/ROOT come from THIS FILE, never git: --measure runs inside the
# staleness stage's copy (experiments/.c55k-<id>-<pid>/), and a git-derived
# EXP would write the REAL record while the copy's declared output never appears.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
CL="$ROOT/.lab/tmp/1fl2-check"
MODE="${1:-run}"
fail() { echo "1FL2 FAIL: $*" >&2; exit 1; }

case "$MODE" in
    run)
        mkdir -p "$ROOT/.lab/tmp/1fl2"
        bash "$EXP/verify_doc_numbers.sh" > "$EXP/output.log" 2>&1 \
            || fail "verify_doc_numbers.sh failed (see experiments/gpu-sim-1fl2/output.log)"
        python3 "$EXP/gen_metrics.py" --write
        python3 "$EXP/gen_metrics.py" --check
        ;;
    --measure)
        python3 "$EXP/gen_metrics.py" --write
        ;;
    --check)
        rm -rf "$CL"; mkdir -p "$CL"
        bash "$EXP/verify_doc_numbers.sh" > "$CL/output.log" 2>&1 \
            || fail "verify_doc_numbers.sh failed on replay (see $CL/output.log)"
        cmp -s "$CL/output.log" "$EXP/output.log" \
            || fail "experiments/gpu-sim-1fl2/output.log is not what the committed verification prints"
        python3 "$EXP/gen_metrics.py" --check "$CL/metrics.json" >/dev/null
        cmp -s "$CL/metrics.json" "$EXP/metrics.json" \
            || fail "experiments/gpu-sim-1fl2/metrics.json is not what the committed transcript derives"
        python3 "$EXP/gen_metrics.py" --check
        ;;
    *) fail "unknown mode '$MODE' (use --measure or --check)" ;;
esac
