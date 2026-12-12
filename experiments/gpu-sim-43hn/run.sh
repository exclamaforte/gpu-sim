#!/usr/bin/env bash
# run.sh -- gpu-sim-43hn: is there cross-rank contention for the model to price?
#
#   ./run.sh            VERIFY (what the pre-submit gate runs): re-collect the
#                       72-cell table into .lab/tmp and `diff -u` it against the
#                       committed one.  Writes NOTHING under experiments/, so a
#                       gate re-execution cannot dirty the record.
#   ./run.sh --measure  MEASURE: the same collection, but it tees output.log and
#                       writes job.json (the CPU run's own record).
#
# CPU ONLY: the "hardware" is the fabric calendar in src/fakegpu_fabric.c plus the
# fake NCCL enforcer.  No CUDA context is created and no kernel runs, so nothing
# here goes through the GPU queue.
set -euo pipefail
# Pin BLAS/OpenMP to one thread (tests/test_pin_coverage.py): this is a measurement of
# the fabric calendar, and a multithreaded BLAS would move the timings under it.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# injp: NOTHING here asks git where the tree is. The staleness stage runs
# this mode in a COPY of the artifact (experiments/.c55k-<id>-<pid>/), and a
# root-derived EXP wrote the REAL record while the copy's never appeared.
# EXP is the COPY (this script's dir); ROOT is the tree it sits in -- the
# copy keeps the same depth, so ../.. is still src/ and include/.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
cd "$ROOT"
SCRATCH="$ROOT/.lab/tmp/43hn_out"
mkdir -p "$SCRATCH"

collect() {
    make >/dev/null 2>&1
    python3 "$EXP/collect_table.py" "$SCRATCH/contention_table.json"
    diff -u "$EXP/contention_table.json" "$SCRATCH/contention_table.json"
    echo "OK: contention table reproducible (72 rows)"
}

case "${1:-}" in
--measure)
    set +e
    collect 2>&1 | tee "$EXP/output.log"
    rc=${PIPESTATUS[0]}
    set -e
    if [ "$rc" -ne 0 ]; then
        echo "FAILED: collection exit $rc (the record was NOT written)" >&2
        exit 1
    fi
    python3 - "$EXP" <<'PY'
import json, sys, pathlib
exp = pathlib.Path(sys.argv[1])
t = json.loads((exp / "contention_table.json").read_text())
rows = t["rows"]
worst = max(abs(r["sample_delta_pct"]) for r in rows)
cells = {(r["N"], r["nranks"]) for r in rows}
doc = {
    "bead": "gpu-sim-43hn",
    "gpu_used": False,
    "cpu_only": True,
    "why_no_gpu": ("the hardware measured here is the MODEL: the fabric calendar and the "
                   "fake NCCL enforcer. No CUDA context is created, no kernel runs, and the "
                   "question is whether the NCCL path produces concurrent transfers for a "
                   "contention term to price -- it does not."),
    "cpu_runs": [{
        "command": "bash experiments/gpu-sim-43hn/run.sh --measure",
        "exit_code": 0,
        "log": "experiments/gpu-sim-43hn/output.log",
        "what": (f"{len(rows)} samples over {len(cells)} (shape, nranks) cells; "
                 f"regime: {t['regime']}"),
        "n_rows": len(rows),
        "n_cells": len(cells),
        "max_delta_pct": round(worst, 4),
    }],
}
(exp / "job.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
print(f"job.json: {len(rows)} rows over {len(cells)} cells, worst |delta| {worst:.4f}%")
PY
    # gpu-sim-43hn (rework): metrics.json had NO producer -- run.sh --measure wrote job.json and
    # the log, and nothing else, so declaring it as the measuring mode compared the committed
    # bytes against themselves (the exact vacuous comparison gpu-sim-96l8 landed to stop).  The
    # record is derived from the table by its own generator, and this is where it runs.
    python3 "$EXP/gen_metrics.py" --write
    ;;
""|--verify)
    collect
    ;;
*)
    echo "usage: run.sh [--measure|--verify]" >&2
    exit 2
    ;;
esac
