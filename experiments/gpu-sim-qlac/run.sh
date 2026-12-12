#!/usr/bin/env bash
# run.sh -- gpu-sim-qlac: the GPU-spawn guard, and the queue wrapper it enforces.
#
#   ./run.sh            VERIFY (what the pre-submit runs): scan the tree with the guard, run the
#                       guard's own tests, and re-derive the two queue facts measured below from
#                       the committed logs.  Writes nothing; spawns no GPU work.
#   ./run.sh --measure  Re-run the scan and the tests, tee output.log.
#
# CPU ONLY: nothing here touches the GPU. The guard is static analysis and the wrapper is proven
# fail-closed with a fake `ts`, which is the point -- a check for GPU spawning must never need a GPU.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# injp: the tree is derived from THIS script, never from git: a copy of the
# artifact (experiments/.c55k-<id>-<pid>/) resolves ../.. to the same tree.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"

run_all() {
    # The record's guard_clean is derived from THIS exit status, not from a sentence in the
    # transcript (PI, 2026-11-30): a check that reads the guard's PROSE rather than its status is a
    # proxy, and it went false the moment the message changed while the guard still exited 0.
    set +e
    python3 scripts/check_gpu_spawns.py
    local grc=$?
    set -e
    echo "guard_exit=$grc"
    python3 -m pytest tests/test_qlac_gpu_spawn_guard.py -q -p no:cacheprovider
    [ "$grc" -eq 0 ]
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
