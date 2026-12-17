#!/usr/bin/env bash
# gpu-sim-jg22: re-measure 7q3w.4's 8-node deliverable on this tree and prove
# the delta against the stored record.
#
#   bash run.sh
#       THE EXPERIMENT.  Re-runs the five-increment 7q3w.4 capture on this tree
#       (CPU float32 + gloo; the GPU is simulated, so nothing goes through the
#       queue), then regenerates this bead's delta record, delta.md, job.json
#       and the transcript copy, and runs the checks below.  ~80 s.
#
#   bash run.sh --measure
#       The artifact's MEASURING MODE (measure.json): regenerate metrics.json /
#       delta.md / job.json from the PINNED stored record and the committed
#       fresh record, then the checks.  Byte-reproducible by construction: the
#       inputs are committed bytes, not this host's clock or memory.
#
#   bash run.sh --check
#       --measure's work WITHOUT writing the record, plus a byte comparison
#       against the committed metrics.json and delta.md.  This is what the
#       pre-submit's "run.sh --check" replays at the tip that would land.
#
# CHECKS (all modes): (1) output.log IS the re-measured run's transcript, byte
# for byte; (2) the 7q3w.4 record is reproducible from ITS committed
# output.log + job.json (capture.py --rebuild, compared byte for byte); (3) the
# negative controls bite (negative_control.py).
#
# CPU-only, no queue: the model math is CPU float32 + gloo; CUDA is visible to
# the probes only for NVML/driver identity.  Scratch lives in .lab/tmp (u6j5:
# never /tmp, never a tracked path).
set -euo pipefail
# injp: NOTHING here asks git where the tree is. The staleness stage runs
# this mode in a COPY of the artifact (experiments/.c55k-<id>-<pid>/), and a
# root-derived EXP wrote the REAL record while the copy's never appeared.
# EXP is the COPY (this script's dir); ROOT is the tree it sits in -- the
# copy keeps the same depth, so ../.. is still src/ and include/.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
cd "$ROOT"
REC="$ROOT/experiments/gpu-sim-7q3w.4"
B="$ROOT/.lab/tmp/jg22"
MODE="${1:-run}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

fail() {
    echo "JG22 FAIL: $*" >&2
    exit 1
}

checks() {
    rm -rf "$B"
    mkdir -p "$B"
    cmp -s "$REC/output.log" "$EXP/output.log" \
        || fail "experiments/gpu-sim-jg22/output.log is not the re-measured run's transcript (compare with experiments/gpu-sim-7q3w.4/output.log)"
    bash "$REC/run.sh" --measure-check "$B/rec-metrics.json" >/dev/null \
        || fail "the 7q3w.4 measuring mode refused the committed transcript/identity (see above)"
    cmp -s "$B/rec-metrics.json" "$REC/metrics.json" \
        || fail "experiments/gpu-sim-7q3w.4/metrics.json is NOT reproducible from its committed output.log + job.json (capture.py --rebuild differs)"
    python3 "$EXP/negative_control.py" \
        || fail "a negative control did not bite: a record that cannot fail is not a record"
    echo "JG22 CHECK OK: transcript copy is the run's bytes; the 7q3w.4 record is a function of its committed transcript + identity; the plants bite"
}

if [ "$MODE" = "run" ] && [ -n "${CUDA_VISIBLE_DEVICES+x}" ] && [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    # CPU-SIDE RE-EXECUTION (ntf6/9hvm precedent).  The harness runs
    # `bash run.sh` with CUDA_VISIBLE_DEVICES EMPTIED (fait: a gate child is
    # CPU-only), and the probes this record is built from NEED the device
    # visibility the record was measured with: a capture here is a DIFFERENT
    # experiment that fails by construction, and it would overwrite the tracked
    # record with its own failure -- leaving the worktree dirty for every later
    # stage (measured: 3 test_hkro_gate_scope failures from exactly that dirt).
    # So this invocation writes its transcript to SCRATCH and verifies the
    # committed artifact; only a caller with the device visible re-measures.
    mkdir -p "$B"
    : > "$B/run-cpu.log"
    {
        echo "CPU-SIDE RE-EXECUTION: CUDA_VISIBLE_DEVICES is empty, so this run does NOT re-capture"
        echo "(the probes need the device visibility the record was measured with).  Verifying the"
        echo "committed artifact instead; transcript of this invocation: .lab/tmp/jg22/run-cpu.log"
        checks
    } 2>&1 | tee -a "$B/run-cpu.log"
    exit "${PIPESTATUS[0]}"
fi

case "$MODE" in
    run)
        python3 "$REC/capture.py" \
            || fail "the five-increment capture failed (see its output above); no record was regenerated"
        python3 "$EXP/delta.py" --write
        cp -f "$REC/output.log" "$EXP/output.log"
        checks
        ;;
    --measure)
        python3 "$EXP/delta.py" --write
        checks
        ;;
    --check)
        python3 "$EXP/delta.py" --check
        checks
        ;;
    *)
        echo "usage: $0 [run|--measure|--check]" >&2
        exit 2
        ;;
esac
