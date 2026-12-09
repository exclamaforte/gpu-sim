#!/usr/bin/env bash
# gpu-sim-etof causal arm: run causal_in_scratch.py in a disposable worktree.
#
# CPU-only (~3.5 min: one full fact recompute). The committed causal.json is this
# script's output; a replay writes to a scratch dir instead of the tracked path.
#
# Usage: causal_fabric_revert.sh <base-commit> [output-json]
set -euo pipefail
ROOT=${ETOF_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
BASE=${1:?base commit}
OUT=${2:-"$ROOT/experiments/gpu-sim-etof/causal.json"}
case "$OUT" in
  /*) ;;
  *) OUT="$ROOT/$OUT" ;;
esac
mkdir -p "$(dirname "$OUT")"
bash "$ROOT/scripts/disposable_worktree.sh" --repo "$ROOT" --commit HEAD -- \
  python3 "$ROOT/experiments/gpu-sim-etof/causal_in_scratch.py" "$BASE" "$OUT"
