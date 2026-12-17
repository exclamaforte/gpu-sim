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
# injp: the tree is derived from THIS script, never from git: a copy of the
# artifact (experiments/.c55k-<id>-<pid>/) resolves ../.. to the same tree.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"

plant_py() {
    # The ROW's plant: drop the liveness test from the sweeper's leak rule. No rebuild needed.
    "$PY" - "$PWD" <<'PYEOF'
import sys
sys.path.insert(0, "scripts")
import fs2y_mutations as m
import os
backup, path = m.MUTATION_FUNCTIONS["64tp_shm_sweeper"](sys.argv[1])
open(path + ".64tp-backup", "w").write(backup)
print("plant applied: 64tp_shm_sweeper", os.path.relpath(path, sys.argv[1]))
PYEOF
}

unplant_py() {
    mv -f scripts/check_shm_leaks.py.64tp-backup scripts/check_shm_leaks.py
    chmod +x scripts/check_shm_leaks.py   # mv carries the backup's mode, which drops the exec bit
    echo "plant reverted: 64tp_shm_sweeper"
}

plant_c() {
    # The C reaper's own plant, kept here (not in the ledger registry): with the unlink gone the
    # SIGKILL test must fail BY ASSERTION. A ledger row cannot do this -- restoring the source
    # bumps its mtime above the rebuilt .so and conftest's freshness guard then dies in
    # pytest_configure (measured: rc=3 INTERNALERROR).
    "$PY" - <<'PYEOF'
import pathlib
p = pathlib.Path("src/fakegpu_fabric.c")
s = p.read_text()
needle = "                shm_unlink(nm);   /* fd stays open: a racer's mapping survives */"
assert needle in s, "plant: reaper anchor missing"
p.with_suffix(".c.64tp-backup").write_text(s)
p.write_text(s.replace(needle, "                (void)nm;   /* MUTATED: leak kept */", 1))
print("plant applied: 64tp reaper unlink removed")
PYEOF
    touch src/fakegpu_fabric.c
    make -j4 libfakegpu.so >/dev/null 2>&1
}

unplant_c() {
    mv -f src/fakegpu_fabric.c.64tp-backup src/fakegpu_fabric.c
    # mv restores the ORIGINAL mtime, which is older than the .o built from the mutant: without this
    # touch, make says "up to date" and the MUTATED library survives its own plant (measured: five
    # consecutive test runs failed on a tree whose source was correct).
    touch src/fakegpu_fabric.c
    make -j4 libfakegpu.so >/dev/null 2>&1
    echo "plant reverted: 64tp reaper unlink restored"
}

run_all() {
    echo "== build"
    make -j4 libfakegpu.so 2>&1 | tail -2
    echo "== leak tests + sweeper tests"
    "$PY" -m pytest -q tests/test_64tp_shm_leak.py tests/test_64tp_shm_reaper.py -p no:cacheprovider
    echo "== /dev/shm: the segments THESE tests create must not survive them"
    # Only this bead's own namespace: a concurrent suite legitimately holds gpusim-chain-* and
    # friends, and counting every gpusim-* file here made this check fail on somebody else's run
    # (measured: 3 segments from another session's chain and contract tests).
    "$PY" scripts/check_shm_leaks.py --strict --prefix 64tp
    echo "== row: 64tp_shm_reap is checked by the gate on the committed tree (not here: the tree is dirty"
    echo "   until the artifact commit, and check_append_only REFUSES a dirty tree by design)"
    echo "== plant 1/2: sweeper counts live owners as leaks -> the bound row test must FAIL by assertion"
    plant_py
    set +e
    "$PY" -m pytest -q "tests/test_64tp_shm_reaper.py::test_a_live_owners_segment_is_not_reported" \
        -p no:cacheprovider 2>&1 | tail -4
    rc1=${PIPESTATUS[0]}
    set -e
    unplant_py
    [ "$rc1" -ne 0 ] || { echo "FAILED: 64tp_shm_sweeper did not bite"; return 1; }
    echo "plant 1/2 bit (pytest exit $rc1, as required)"

    echo "== plant 2/2: the reaper's unlink removed -> the SIGKILL test must FAIL by assertion"
    plant_c
    set +e
    "$PY" -m pytest -q "tests/test_64tp_shm_leak.py::test_a_killed_run_leaves_a_segment_and_the_next_attach_reaps_it" \
        -p no:cacheprovider 2>&1 | tail -4
    rc2=${PIPESTATUS[0]}
    set -e
    unplant_c
    [ "$rc2" -ne 0 ] || { echo "FAILED: the C reaper plant did not bite"; return 1; }
    echo "plant 2/2 bit (pytest exit $rc2, as required)"
    echo "plant bit (pytest exit $rc1/$rc2, as required)"
}

case "${1:-}" in
    --measure)
        set +e
        # The artifact is committed: an absolute worktree path in it is a machine path AND a
        # prunable-worktree reference (the pre-submit refused the log for exactly that). Strip the
        # tree root from everything the stages print.
        run_all 2>&1 | sed -e "s|$PWD/||g" | tee "$HERE/output.log"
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
