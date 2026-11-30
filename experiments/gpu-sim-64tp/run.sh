#!/usr/bin/env bash
# run.sh -- gpu-sim-64tp: a killed run must not be able to fill /dev/shm for the next one.
#
#   ./run.sh            VERIFY: build, the leak tests, the mutation plant, then metrics --verify.
#   ./run.sh --measure  The same, tee'd to output.log, then metrics.json from that log.
#
# CPU ONLY: the subject is a shared-memory file and a SIGBUS on page touch. No GPU is involved and
# none is requested; the GPU guard (gpu-sim-qlac) would rightly refuse one from here anyway.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(git rev-parse --show-toplevel)"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"

plant() {
    # The row's plant: keep the reaper's scan, drop its unlink. The bound test must FAIL BY
    # ASSERTION with the mutation applied -- a plant that fails by exception would certify nothing.
    "$PY" - "$PWD" <<'PYEOF'
import sys
sys.path.insert(0, "scripts")
import fs2y_mutations as m
backup, path = m.MUTATION_FUNCTIONS["64tp_shm_reap"](sys.argv[1])
open(path + ".64tp-backup", "w").write(backup)
print("plant applied:", path)
PYEOF
}

unplant() {
    mv -f src/fakegpu_fabric.c.64tp-backup src/fakegpu_fabric.c
    # mv restores the ORIGINAL mtime, which is older than the .o built from the mutant: without this
    # touch, make says "up to date" and the MUTATED library survives its own plant (measured: five
    # consecutive test runs failed on a tree whose source was correct).
    touch src/fakegpu_fabric.c
    make -j4 libfakegpu.so >/dev/null 2>&1
    echo "plant reverted"
}

run_all() {
    echo "== build"
    make -j4 libfakegpu.so 2>&1 | tail -2
    echo "== leak tests (6)"
    "$PY" -m pytest -q tests/test_64tp_shm_leak.py -p no:cacheprovider
    echo "== shm state after the tests (must be empty)"
    n=1
    for _ in 1 2 3 4 5; do
        n=$(ls /dev/shm/gpusim-* 2>/dev/null | wc -l)
        [ "$n" -eq 0 ] && break
        sleep 1
    done
    echo "segments left: $n"
    if [ "$n" -ne 0 ]; then
        ls -la /dev/shm/gpusim-*
        echo "FAILED: $n segment(s) left behind by the tests above"
        return 1
    fi
    echo "== row: 64tp_shm_reap is checked by the gate on the committed tree (not here: the tree is dirty"
    echo "   until the artifact commit, and check_append_only REFUSES a dirty tree by design)"
    echo "== plant: the reaper's unlink removed -> the bound test must fail ByAssertion"
    plant
    make -j4 libfakegpu.so >/dev/null 2>&1
    set +e
    "$PY" -m pytest -q "tests/test_64tp_shm_leak.py::test_a_killed_run_leaves_a_segment_and_the_next_attach_reaps_it" \
        -p no:cacheprovider 2>&1 | tail -6
    rc=${PIPESTATUS[0]}
    set -e
    unplant
    if [ "$rc" -eq 0 ]; then
        echo "FAILED: the plant did not bite -- the bound test passed with the reaper's unlink removed"
        return 1
    fi
    echo "plant bit (pytest exit $rc, as required)"
}

case "${1:-}" in
    --measure)
        set +e
        run_all 2>&1 | tee "$HERE/output.log"
        rc=${PIPESTATUS[0]}
        set -e
        "$PY" "$HERE/make_metrics.py"
        [ "$rc" -eq 0 ] || { echo "FAILED: run_all exit $rc" >&2; exit 1; }
        ;;
    ""|--verify)
        run_all
        "$PY" "$HERE/make_metrics.py" --verify
        ;;
    *)
        echo "usage: run.sh [--measure|--verify]" >&2
        exit 2
        ;;
esac
