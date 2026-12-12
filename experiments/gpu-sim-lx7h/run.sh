#!/usr/bin/env bash
# gpu-sim-lx7h: the preflight reads the quantity that actually fails.
#
#   bash run.sh              run the verification, write output.log, derive metrics.json
#   bash run.sh --measure    re-derive metrics.json from the COMMITTED output.log
#   bash run.sh --check      re-run into scratch, byte-compare transcript and metrics
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# EXP from THIS FILE, never from git: --measure runs inside the staleness stage's
# copy at <root>/experiments/.c55k-<id>-<pid>/ (gpu-sim-injp), where `git rev-parse
# --show-toplevel` would resolve to the REAL tree and the copy's record would never
# be produced.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
CL="$ROOT/.lab/tmp/lx7h-check"
MODE="${1:-run}"
fail() { echo "LX7H FAIL: $*" >&2; exit 1; }

case "$MODE" in
    run)
        cd "$ROOT"
        mkdir -p "$ROOT/.lab/tmp/lx7h"
        bash "$EXP/verify_preflight.sh" > "$EXP/output.log" 2>&1 \
            || fail "verify_preflight.sh failed (see experiments/gpu-sim-lx7h/output.log)"
        python3 "$EXP/gen_metrics.py" --write
        python3 "$EXP/gen_metrics.py" --check
        ;;
    --measure)
        python3 "$EXP/gen_metrics.py" --write
        ;;
    --check)
        cd "$ROOT"
        rm -rf "$CL"; mkdir -p "$CL"
        bash "$EXP/verify_preflight.sh" > "$CL/output.log" 2>&1 \
            || fail "verify_preflight.sh failed on replay (see $CL/output.log)"
        cmp -s "$CL/output.log" "$EXP/output.log" \
            || fail "experiments/gpu-sim-lx7h/output.log is not what the committed verification prints"
        python3 "$EXP/gen_metrics.py" --check "$CL/metrics.json" >/dev/null
        cmp -s "$CL/metrics.json" "$EXP/metrics.json" \
            || fail "experiments/gpu-sim-lx7h/metrics.json is not what the committed transcript derives"
        python3 "$EXP/gen_metrics.py" --check
        ;;
    *) fail "unknown mode '$MODE' (use --measure or --check)" ;;
esac
