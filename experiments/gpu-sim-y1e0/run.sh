#!/usr/bin/env bash
# gpu-sim-y1e0: the record for the shared-gate-root deletion.
#
#   bash run.sh            ~40 s, CPU-only
#       Run the reproducer three times (the measured deleter's shape) and the
#       safe-shape mutant once, write the transcript to output.log, then derive
#       metrics.json from that transcript. The mutant MUST fail to reproduce;
#       the driver refuses to write a record otherwise.
#
#   bash run.sh --measure
#       The artifact's measuring mode (measure.json): re-derive metrics.json
#       from the COMMITTED output.log (a pure function of committed bytes),
#       without re-running the reproduction.
#
#   bash run.sh --check
#       Replay the record into scratch, compare it with the committed transcript
#       BYTE for byte, re-derive metrics.json into scratch and compare it with
#       the committed record. Never writes a tracked file.
#
# WHY THIS EXISTS: the branch carried the instruments, the measured diagnosis
# and a reproducer, but no run.sh/metrics.json/output.log/job.json, and the
# pre-submit refused it for exactly that. The transcript is derived, never
# hand-edited; the spaces and paths it could have carried are not printed.
set -euo pipefail
# Pin BLAS/OMP thread pools (tests/test_pin_coverage.py): an unpinned pool
# oversubscribes the 2-core CPU budget this record runs under.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# injp: EXP/ROOT come from THIS FILE, never git: --measure runs inside the
# staleness stage's copy, and a git-derived EXP would write the REAL record.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
MODE="${1:-run}"

fail() { echo "Y1E0 FAIL: $*" >&2; exit 1; }

case "$MODE" in
    run)
        python3 "$EXP/gen_record.py" > "$EXP/output.log" 2>&1 \
            || { tail -5 "$EXP/output.log" >&2; fail "gen_record.py failed (see experiments/gpu-sim-y1e0/output.log)"; }
        python3 "$EXP/gen_metrics.py" --write
        python3 "$EXP/gen_metrics.py" --check
        ;;
    --measure)
        python3 "$EXP/gen_metrics.py" --write
        python3 "$EXP/gen_metrics.py" --check
        ;;
    --check)
        CL="$ROOT/.lab/tmp/y1e0-record-check"
        rm -rf "$CL"
        mkdir -p "$CL"
        python3 "$EXP/gen_record.py" > "$CL/output.log" 2>&1 \
            || fail "gen_record.py failed on replay (see $CL/output.log)"
        cmp -s "$CL/output.log" "$EXP/output.log" \
            || fail "experiments/gpu-sim-y1e0/output.log is not what the committed record prints"
        python3 "$EXP/gen_metrics.py" --write --out "$CL/metrics.json" >/dev/null
        cmp -s "$CL/metrics.json" "$EXP/metrics.json" \
            || fail "experiments/gpu-sim-y1e0/metrics.json is not what the committed transcript derives"
        ;;
    *)
        fail "unknown mode '$MODE' (use --measure or --check)"
        ;;
esac
