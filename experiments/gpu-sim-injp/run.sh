#!/usr/bin/env bash
# gpu-sim-injp: every DECLARED measuring mode must survive being run in a COPY.
#
#   bash run.sh              the guard arms + the corpus audit, into output.log,
#                            then metrics.json derived from that transcript
#   bash run.sh --measure    re-derive metrics.json from the COMMITTED output.log
#   bash run.sh --check      re-run into scratch and require the derivative to
#                            equal the committed record, and zero FAIL rows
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
B="${TMPDIR:-/var/tmp}/injp"          # scratch OFF the tree: /tmp is quota-limited (u6j5)
mkdir -p "$B"                      # TMPDIR may itself be .../injp (the gate sets it per bead)
MODE="${1:-run}"
fail() { echo "INJP FAIL: $*" >&2; exit 1; }

case "$MODE" in
    run)
        cd "$ROOT"
        : > "$EXP/output.log"
        python3 -m pytest -q tests/test_injp_copy_safe_measure.py >"$B/tests.log" 2>&1 \
            || { tail -20 "$B/tests.log"; fail "the guard arms failed (see $B/tests.log)"; }
        tail -1 "$B/tests.log" | sed 's/ in [0-9.]*s$//' | sed 's/^/injp guard: /' >> "$EXP/output.log"
        python3 "$EXP/audit_copy_safe.py" >> "$EXP/output.log" 2>&1 \
            || { tail -30 "$EXP/output.log"; fail "the copy audit found a failing artifact"; }
        cat "$EXP/output.log"
        python3 "$EXP/gen_metrics.py" --write
        python3 "$EXP/gen_metrics.py" --check
        ;;
    --measure)
        python3 "$EXP/gen_metrics.py" --write
        ;;
    --check)
        cd "$ROOT"
        rm -rf "$B"; mkdir -p "$B"
        python3 -m pytest -q tests/test_injp_copy_safe_measure.py >"$B/tests.log" 2>&1 \
            || { tail -20 "$B/tests.log"; fail "the guard arms failed on replay"; }
        python3 "$EXP/audit_copy_safe.py" >"$B/audit.log" 2>&1 \
            || { tail -30 "$B/audit.log"; fail "the copy audit found a failing artifact on replay"; }
        tail -1 "$B/tests.log" | sed 's/ in [0-9.]*s$//' | sed 's/^/injp guard: /' > "$B/replay.log"
        cat "$B/audit.log" >> "$B/replay.log"
        python3 "$EXP/gen_metrics.py" --check "$B/replay.log"
        ;;
    *) fail "unknown mode '$MODE' (use --measure or --check)" ;;
esac
