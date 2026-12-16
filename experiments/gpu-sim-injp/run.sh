#!/usr/bin/env bash
# gpu-sim-injp: every DECLARED measuring mode must survive being run in a COPY.
#
#   bash run.sh              the guard arms + the corpus audit, into output.log,
#                            then metrics.json derived from that transcript
#   bash run.sh --measure    re-derive metrics.json from the COMMITTED output.log
#   bash run.sh --check      bounded replay for the gate's 180s --check bound:
#                            record derivation + guard arms + representative sample
#
# WHY: the staleness stage (yesa) runs a declared measuring mode in a COPY at
# <root>/experiments/.c55k-<id>-<pid>/ and refuses when the copy's declared output
# does not appear. A run.sh opening with `cd "$(git rev-parse --show-toplevel)"`
# writes the REAL record from inside the copy, so the stage refuses the moment
# some future branch touches that artifact's record. Latent, not loud -- this
# artifact makes the whole corpus measurable in one table (audit_copy_safe.py).
set -euo pipefail
# Pin BLAS/OMP thread pools (tests/test_pin_coverage.py): the audit runs artifact
# measuring modes on a 2-core budget and an unpinned pool oversubscribes it.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# EXP is THIS file's dir, never a git-derived path: this artifact's own record is
# produced under the same copy rule it audits (see the header of the guard test).
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
MODE="${1:-run}"
fail() { echo "INJP FAIL: $*" >&2; exit 1; }
# gpu-sim-89mu: the gate's TMPDIR can be INSIDE a work tree (the pytest conftest
# refuses that), so pick scratch OUTSIDE every work tree and remove it on exit.
if [ "$MODE" = "run" ] || [ "$MODE" = "--check" ]; then
    cd "$ROOT"
    SCRATCH="$(python3 scripts/gate_tmpdir.py)" || fail "no TMPDIR outside every work tree"
    export TMPDIR="$SCRATCH" TEMP="$SCRATCH" TMP="$SCRATCH"
    trap 'rm -rf "$SCRATCH"' EXIT
    B="$TMPDIR/injp"
    mkdir -p "$B"
fi

case "$MODE" in
    run)
        # Build the transcript OUTSIDE output.log: the audit itself audits this
        # artifact, and a live-truncated output.log would make its copy run refuse.
        NEW="$B/transcript.log"
        : > "$NEW"
        python3 -m pytest -q tests/test_injp_copy_safe_measure.py >"$B/tests.log" 2>&1 \
            || { tail -20 "$B/tests.log"; fail "the guard arms failed (see $B/tests.log)"; }
        tail -1 "$B/tests.log" | sed 's/ in [0-9.]*s$//' | sed 's/^/injp guard: /' >> "$NEW"
        python3 "$EXP/audit_copy_safe.py" >> "$NEW" 2>&1 \
            || { tail -30 "$NEW"; fail "the copy audit found a failing artifact"; }
        cp -f "$NEW" "$EXP/output.log"
        cat "$EXP/output.log"
        python3 "$EXP/gen_metrics.py" --write
        python3 "$EXP/gen_metrics.py" --check
        ;;
    --measure)
        python3 "$EXP/gen_metrics.py" --write
        ;;
    --check)
        # The pre-submit gate runs this under a 180s timeout (42aa), while the full
        # 68-artifact audit includes kme7's ~484s walk (~11 min total). This mode
        # checks what fits in the bound and SAYS what it checked: the committed
        # metrics must derive from the committed transcript; the four guard arms
        # must pass; and the gate's own copy-based checker must reproduce the
        # committed PASS verdicts for a representative sample (five bead-known
        # artifacts, this artifact, and landed fixes). The full table is written by
        # `bash run.sh` (mode `run`), which produced the committed output.log.
        SAMPLE="gpu-sim-so38,gpu-sim-yc8k,gpu-sim-vxle,gpu-sim-ox7m,gpu-sim-1fl2,gpu-sim-7q3w.4,gpu-sim-89mu,gpu-sim-a225,gpu-sim-lx7h,gpu-sim-hc4w,gpu-sim-injp"
        python3 "$EXP/gen_metrics.py" --check
        python3 -m pytest -q tests/test_injp_copy_safe_measure.py >"$B/tests.log" 2>&1 \
            || { tail -20 "$B/tests.log"; fail "the guard arms failed on replay"; }
        python3 "$EXP/audit_copy_safe.py" --only "$SAMPLE" >"$B/audit.log" 2>&1 \
            || { tail -30 "$B/audit.log"; fail "the sample copy audit found a failing artifact on replay"; }
        tail -1 "$B/tests.log" | sed 's/ in [0-9.]*s$//' | sed 's/^/injp guard: /'
        cat "$B/audit.log"
        python3 "$EXP/gen_metrics.py" --check-sample "$SAMPLE" "$B/audit.log"
        ;;
    *) fail "unknown mode '$MODE' (use --measure or --check)" ;;
esac
