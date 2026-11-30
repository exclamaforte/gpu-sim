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
cd "$(git rev-parse --show-toplevel)"
HERE="$(cd "$(dirname "$0")" && pwd)"

run_all() {
    python3 scripts/check_gpu_spawns.py
    python3 -m pytest tests/test_qlac_gpu_spawn_guard.py -q -p no:cacheprovider
}

case "${1:-}" in
    --measure)
        run_all 2>&1 | tee "$HERE/output.log"
        python3 "$HERE/make_metrics.py"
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
