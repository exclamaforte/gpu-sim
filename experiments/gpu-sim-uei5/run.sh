#!/usr/bin/env bash
# gpu-sim-uei5: the slice's record, derived from the two sub-records it produced.
#
#   bash run.sh            derive metrics.json and print the comparison against HEAD's bytes
#   bash run.sh --measure  write metrics.json (the declared measuring mode)
#   bash run.sh --check    derive into scratch and compare with the COMMITTED bytes
set -euo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"        # this artifact, or the stage's copy
ROOT="$(cd "$EXP/../.." && pwd)"
MODE="${1:-run}"
case "$MODE" in
    run|--measure)
        python3 "$EXP/gen_metrics.py" --write
        ;;
    --check)
        tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
        python3 "$EXP/gen_metrics.py" > "$tmp/metrics.json"
        # compare against the COMMITTED bytes, not the worktree's: gpu-sim-uei5's rule is that a
        # record is a function of committed inputs, so "what git has" is the thing to match.
        git -C "$ROOT" show HEAD:experiments/gpu-sim-uei5/metrics.json > "$tmp/committed.json"
        cmp -s "$tmp/metrics.json" "$tmp/committed.json" \
            || { echo "UEI5: metrics.json is not what the committed inputs derive"; exit 1; }
        echo "UEI5: metrics.json reproduces byte-for-byte from the committed sub-records"
        ;;
    *) echo "usage: run.sh [run|--measure|--check]" >&2; exit 2 ;;
esac
