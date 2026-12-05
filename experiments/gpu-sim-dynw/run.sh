#!/usr/bin/env bash
# gpu-sim-dynw: recompute the record from THIS tree and refuse on any mismatch.
#
# The fix lives in the harness (pi-research-lab, branch lab/gpu-sim-dynw); this
# repo owns the record. Point HARNESS_ROOT at a checkout of that branch and the
# four arms are re-run and their results compared against the committed
# arm_results.json; with no HARNESS_ROOT the record is still regenerated, which
# is what the gate's staleness stage requires of run.sh.
#
# No tracked file is written: everything goes to .lab/tmp/dynw-record and is
# diffed against the committed bytes.
set -euo pipefail
# v5l3 pin coverage: every experiments/*/run.sh carries the five BLAS/OpenMP pins.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SCRATCH="$REPO/.lab/tmp/dynw-record"
rm -rf "$SCRATCH"
mkdir -p "$SCRATCH"
HARNESS="${HARNESS_ROOT:-}"

if [[ -n "$HARNESS" ]]; then
    PY="$HARNESS/bin/python"
    [[ -x "$PY" ]] || PY=python3
    # The exit code recorded in arm_results.json is the LIVE process's, not a
    # literal: a set -e abort would otherwise make the field an asserted value
    # wearing a derived value's clothes (reviewer item b on this bead).
    set +e
    ( cd "$HARNESS" && env -u LAB_ROOT -u LAB_ROLE -u LAB_BRIDGE_SOCK \
        CUDA_VISIBLE_DEVICES= "$PY" -m pytest -v \
        tests/test_dynw_partial_capture.py ) > "$SCRATCH/arms.raw" 2>&1
    ARMS_RC=$?
    set -e
    echo "harness arms exit $ARMS_RC (raw log $SCRATCH/arms.raw)"
    # SANITIZED, deliberately: an artifact may not cite a prunable worktree (this
    # bead's first submission was refused for exactly that), so the checkout and
    # the interpreter are replaced by the arguments they came from. The committed
    # output.log is this same transformation of the same command.
    PYREAL="$( "$PY" -c 'import sys; print(sys.executable)' )"
    sed -e "s|$PYREAL|\$HARNESS_PYTHON|g" -e "s|$HARNESS|\$HARNESS_ROOT|g" \
        "$SCRATCH/arms.raw" > "$SCRATCH/arms.log"
    python3 "$HERE/gen_arm_results.py" "$SCRATCH/arms.log" "$ARMS_RC" \
        > "$SCRATCH/arm_results.json"
    if ! diff -u "$HERE/arm_results.json" "$SCRATCH/arm_results.json"; then
        echo "REFUSE: arm_results.json is not what a fresh run of the harness arms produces"
        exit 1
    fi
    if [[ "$ARMS_RC" -ne 0 ]]; then
        echo "REFUSE: the harness arms exited $ARMS_RC"
        exit 1
    fi
    echo "OK: arm_results.json matches a fresh run of the harness arms"
else
    echo "note: HARNESS_ROOT unset -- the arms are not re-run; the record is regenerated below"
fi

# The record is an OUTPUT of this command (measure.json declares it): the
# staleness stage moves metrics.json aside and requires the measuring mode to
# recreate it, then compares the bytes itself. So the generator writes it in
# place -- and when a prior copy exists here, a mismatch is refused after the
# committed bytes are put back, so a drifted tree never keeps its own rewrite.
SNAPSHOT="$SCRATCH/metrics.before.json"
if [[ -f "$HERE/metrics.json" ]]; then
    cp "$HERE/metrics.json" "$SNAPSHOT"
fi
python3 "$HERE/gen_metrics.py" > /dev/null
if [[ -f "$SNAPSHOT" ]]; then
    if ! diff -u "$SNAPSHOT" "$HERE/metrics.json"; then
        cp "$SNAPSHOT" "$HERE/metrics.json"
        echo "REFUSE: metrics.json is not what gen_metrics.py produces from arm_results.json"
        exit 1
    fi
    echo "OK: metrics.json matches a fresh generation from the committed arm results"
else
    echo "OK: metrics.json regenerated (no prior copy existed in this tree)"
fi
