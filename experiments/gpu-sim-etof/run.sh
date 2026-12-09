#!/usr/bin/env bash
# gpu-sim-etof: replay the reviewed regeneration and check its record.
#
# In ONE disposable worktree at HEAD:
#   - run --write TWICE: the first must equal the committed artifact byte-for-byte,
#     the second must be a no-op (idempotency);
#   - run --full: the committed artifact must match the facts the current model
#     produces, prose included.
# Then gen_metrics.py --check: rebuild the drift table from the pinned base, re-run
# the prose assertions, verify the causal arm's recorded reverted-FABRICS result and
# the committed artifact's sha.
#
# CPU-only: no device, no CUDA, ~10 min for the three recomputes. Not a gpqueue job.
# The transcript is printed with the per-run paths replaced by <root>/<scratch-tree>/
# <run-dir>, so the committed output.log does not change with the directory it runs in.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

ROOT=${ETOF_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
OUT=${ETOF_RUN_OUT:-"$ROOT/.lab/tmp/etof-run-$(date +%Y%m%dT%H%M%S)"}
mkdir -p "$OUT"
case "${TMPDIR:-}" in
  "$ROOT"*) TMPDIR=$(python3 "$ROOT/scripts/gate_tmpdir.py"); export TMPDIR ;;
  "") TMPDIR=$(python3 "$ROOT/scripts/gate_tmpdir.py"); export TMPDIR ;;
esac

RAW="$OUT/raw.log"
{
  sha=$(sha256sum "$ROOT/docs/model_facts.json" | cut -d' ' -f1)
  echo "etof: committed artifact sha256=$sha"
  ETOF_OUT="$OUT" bash "$ROOT/scripts/disposable_worktree.sh" --repo "$ROOT" --commit HEAD -- \
    bash "$ROOT/experiments/gpu-sim-etof/regen_in_scratch.sh" "$sha"
  python3 "$ROOT/experiments/gpu-sim-etof/gen_metrics.py" --check
  echo "OK: etof regeneration replay complete"
} > "$RAW" 2>&1

# Strip the per-run paths this invocation chose; the transcript is a function of the
# code, not of the directory (the lab's environment-leak rule).
sed -e "s|$OUT|<run-dir>|g" \
    -e "s|$ROOT/\.lab/tmp/disposable\.[0-9]*\.[0-9]*|<scratch-tree>|g" \
    -e "s|$ROOT|<root>|g" "$RAW"
