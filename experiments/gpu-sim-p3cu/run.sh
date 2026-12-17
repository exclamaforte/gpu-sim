#!/usr/bin/env bash
# run.sh -- gpu-sim-p3cu: a stage the machine prevented is DEFERRED, never a red, never a pass.
#
#   ./run.sh            VERIFY: the two test files, the ledger row and the checker's own summary.
#                       Writes nothing, spawns no GPU work.
#   ./run.sh --measure  The same, tee'd to output.log, then metrics.json from that log.
#
# CPU ONLY: this bead is about how a check reports a subprocess the MACHINE killed. It needs no GPU
# and must never ask for one -- the whole point is what happens when the box is starved.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# injp: the tree is derived from THIS script, never from git: a copy of the
# artifact (experiments/.c55k-<id>-<pid>/) resolves ../.. to the same tree.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"

run_all() {
    python3 -m pytest -q tests/test_p3cu_signal_rows.py tests/test_p3cu_gate_deferred.py \
        -p no:cacheprovider
    python3 scripts/check_append_only.py --rows p3cu_deferred_stage
}

case "${1:-}" in
    --measure)
        set +e
        run_all 2>&1 | tee "$HERE/output.log"
        rc=${PIPESTATUS[0]}
        set -e
        python3 "$HERE/make_metrics.py"
        [ "$rc" -eq 0 ] || { echo "FAILED: run_all exit $rc" >&2; exit 1; }
        ;;
    ""|--verify)
        run_all
        python3 "$HERE/make_metrics.py" --verify
        ;;
    *)
        echo "usage: run.sh [--measure|--verify]" >&2
        exit 2
        ;;
esac
