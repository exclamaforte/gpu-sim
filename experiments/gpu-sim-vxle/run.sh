#!/usr/bin/env bash
# gpu-sim-vxle: the reviewed env-sensitive list declares the workspace test.
#
#   bash run.sh
#       Run verify_env_sensitive.sh, write output.log, derive metrics.json.
#   bash run.sh --measure
#       Re-derive metrics.json from the COMMITTED output.log.
#   bash run.sh --check
#       Re-run into scratch, byte-compare transcript and metrics, assert the
#       list still carries the entry and its window.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# injp: EXP/ROOT come from THIS FILE, never git: --measure runs inside the
# staleness stage's copy, and a git-derived EXP would write the REAL record.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
CL="$ROOT/.lab/tmp/vxle-check"
MODE="${1:-run}"

fail() { echo "VXLE FAIL: $*" >&2; exit 1; }

assert_list_shape() {
    grep -q '^test_94pp_read_only_integration\.test_read_only_mode_is_not_refused_in_the_integration_tree' \
        "$ROOT/tests/environment_sensitive_ids.txt" \
        || fail "the reviewed list no longer declares the workspace test"
    grep -q '(2026-12-12)' "$ROOT/tests/environment_sensitive_ids.txt" \
        || fail "the entry carries no dated window"
    grep -Fq 'INTEGRATION = Path("/home/gabe/Documents/gpu-sim")' \
        "$ROOT/tests/test_94pp_read_only_integration.py" \
        || fail "the workspace test no longer hardcodes the developer's path: its entry is stale"
}

case "$MODE" in
    run)
        mkdir -p "$ROOT/.lab/tmp/vxle"
        bash "$EXP/verify_env_sensitive.sh" > "$EXP/output.log" 2>&1 \
            || fail "verify_env_sensitive.sh failed (see experiments/gpu-sim-vxle/output.log)"
        python3 "$EXP/gen_metrics.py" --write
        assert_list_shape
        python3 "$EXP/gen_metrics.py" --check
        ;;
    --measure)
        python3 "$EXP/gen_metrics.py" --write
        assert_list_shape
        ;;
    --check)
        rm -rf "$CL"; mkdir -p "$CL"
        bash "$EXP/verify_env_sensitive.sh" > "$CL/output.log" 2>&1 \
            || fail "verify_env_sensitive.sh failed on replay (see $CL/output.log)"
        cmp -s "$CL/output.log" "$EXP/output.log" \
            || fail "experiments/gpu-sim-vxle/output.log is not what the committed verification prints"
        python3 "$EXP/gen_metrics.py" --check "$CL/metrics.json" >/dev/null
        cmp -s "$CL/metrics.json" "$EXP/metrics.json" \
            || fail "experiments/gpu-sim-vxle/metrics.json is not what the committed transcript derives"
        assert_list_shape
        python3 "$EXP/gen_metrics.py" --check
        ;;
    *) fail "unknown mode '$MODE' (use --measure or --check)" ;;
esac
