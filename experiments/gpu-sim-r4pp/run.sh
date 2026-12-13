#!/usr/bin/env bash
# gpu-sim-r4pp: nine measure.json declarations, checked against what their artifacts can do.
#
#   bash run.sh              structural audit + every measuring mode re-executed in the stage's COPY,
#                            written to output.log and derived into metrics.json
#   bash run.sh --measure    re-derive metrics.json from the COMMITTED output.log (the declared mode)
#   bash run.sh --check      cheap: the committed transcript's recorded INPUT DIGEST must match this
#                            tree's, and the record must re-derive from the transcript (the gate's
#                            180s bound cannot afford the 642s replay; see --check-full)
#   bash run.sh --check-full the replay the digest stands for: regenerate the whole transcript and
#                            compare it and the record byte for byte (642s measured)
set -euo pipefail
# The record lives where this script runs (the artifact, or the stage's COPY of it); the tree is
# two levels up in both cases. Compute it from the script BEFORE any cd (gpu-sim-c55k).
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
# tests/test_pin_coverage.py requires the FIVE pins by name (NUMEXPR_NUM_THREADS, not the
# NUMEXPR_MAX_THREADS this script first carried -- the lint refused the row v5l3_pin_coverage).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
MODE="${1:-run}"
CL="$ROOT/.lab/tmp/r4pp-check"

case "$MODE" in
    run)
        mkdir -p "$ROOT/.lab/tmp/r4pp"
        rc=0
        python3 "$EXP/verify_declarations.py" > "$EXP/output.log" 2>&1 || rc=$?
        tail -14 "$EXP/output.log"
        python3 "$EXP/make_metrics.py" --write || { echo "R4PP: the record says not all declarations hold"; exit 1; }
        [ "$rc" -eq 0 ] || { echo "R4PP: the audit FAILED (the record says so)"; exit 1; }
        ;;
    --measure)
        python3 "$EXP/make_metrics.py" --write
        ;;
    --check)
        # The digest the COMMITTED transcript carries, against the digest of the inputs in this tree.
        # A mismatch is a refusal, not a pass: it means an input moved and a replay is owed.
        want="$(head -1 "$EXP/output.log" | sed -n 's/^R4PPDIGEST inputs=//p')"
        have="$(python3 "$EXP/verify_declarations.py" --digest)"
        [ -n "$want" ] || { echo "R4PP: the committed transcript carries no R4PPDIGEST line"; exit 1; }
        [ "$want" = "$have" ] || {
            echo "R4PP: an input moved since the committed transcript (digest $want -> $have)."
            echo "R4PP: re-derive it with 'bash run.sh --check-full' (642s) -- the digest covers the"
            echo "R4PP: checker, make_metrics.py, every measure.json and every non-output file of the"
            echo "R4PP: nine artifacts, so this is the only way the 180s gate can witness the replay."
            exit 1
        }
        python3 "$EXP/make_metrics.py" --check
        ;;
    --check-full)
        rm -rf "$CL"; mkdir -p "$CL"
        python3 "$EXP/verify_declarations.py" > "$CL/output.log" 2>&1 || true
        cmp -s "$CL/output.log" "$EXP/output.log" \
            || { echo "R4PP: experiments/gpu-sim-r4pp/output.log is not what the committed code prints"; exit 1; }
        python3 "$EXP/make_metrics.py" --check
        ;;
    *) echo "usage: run.sh [--measure|--check|--check-full]" >&2; exit 2 ;;
esac
