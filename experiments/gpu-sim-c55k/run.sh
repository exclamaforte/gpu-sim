#!/usr/bin/env bash
# gpu-sim-c55k: the staleness checker runs in a COPY and never repairs the tree.
#
#   bash run.sh              run the verification, write output.log, derive metrics.json
#   bash run.sh --measure    re-derive metrics.json from the COMMITTED output.log
#   bash run.sh --check      re-run into scratch, byte-compare transcript and metrics
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# EXP comes from THIS FILE, never from git: the staleness stage re-executes the
# declared command INSIDE a copy at <root>/experiments/.c55k-<id>-<pid>/, and
# `git rev-parse --show-toplevel` from there resolves to the REAL tree -- the
# --measure mode would then write the real record and the copy's declared output
# would never be produced (measured: the yesa stage refused exactly that).
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
CL="$ROOT/.lab/tmp/c55k-check"
MODE="${1:-run}"
fail() { echo "C55K FAIL: $*" >&2; exit 1; }

case "$MODE" in
    run)
        cd "$ROOT"
        bash "$EXP/verify_copy_checker.sh" > "$EXP/output.log" 2>&1 \
            || fail "verify_copy_checker.sh failed (see experiments/gpu-sim-c55k/output.log)"
        python3 "$EXP/gen_metrics.py" --write
        python3 "$EXP/gen_metrics.py" --check
        ;;
    --measure)
        python3 "$EXP/gen_metrics.py" --write
        ;;
    --check)
        cd "$ROOT"
        rm -rf "$CL"; mkdir -p "$CL"
        bash "$EXP/verify_copy_checker.sh" > "$CL/output.log" 2>&1 \
            || fail "verify_copy_checker.sh failed on replay (see $CL/output.log)"
        cmp -s "$CL/output.log" "$EXP/output.log" \
            || fail "experiments/gpu-sim-c55k/output.log is not what the committed verification prints"
        python3 "$EXP/gen_metrics.py" --check "$CL/metrics.json" >/dev/null
        cmp -s "$CL/metrics.json" "$EXP/metrics.json" \
            || fail "experiments/gpu-sim-c55k/metrics.json is not what the committed transcript derives"
        python3 "$EXP/gen_metrics.py" --check
        ;;
    *) fail "unknown mode '$MODE' (use --measure or --check)" ;;
esac
