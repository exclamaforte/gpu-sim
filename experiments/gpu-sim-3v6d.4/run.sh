#!/bin/bash
# run.sh -- gpu-sim-3v6d.4: run a parallel config's step pattern through the fabric
# clock and compare it, term by term, with epic_cluster/parallelism_search.py.
#
#   ./run.sh            VERIFY (what the pre-submit gate runs): re-derive
#                       metrics.json from the committed summary.json, assert byte
#                       identity, print the per-term table.  Writes nothing, so a
#                       gate re-execution cannot dirty the record.
#   ./run.sh --measure  MEASURE: the 42 feasible configs at N=8, one collective per
#                       comm_bytes key at its own group size and message count, and
#                       write summary.json + timeline.jsonl + metrics.json +
#                       output.log + job.json.
#
# CPU ONLY, so nothing here goes through the GPU queue: the "hardware" is the
# modelled fabric (fake NCCL's ring/p2p predictors plus the 3v6d.2 calendar, which
# enforces ncclAllReduce), and no CUDA context is ever created.  job.json therefore
# records a cpu_runs entry and says why.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W=$(cd "$HERE/../.." && pwd)
cd "$W"
# Project invariant (tests/test_pin_coverage.py): every experiment run.sh pins the
# BLAS/OpenMP pools so a measurement is not contaminated by whatever load the box
# happens to be under.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OUT="$HERE"
# Per-collective traces are scratch, not artifacts: the fabric publishes a /dev/shm
# segment per (run id, link) and a whole-family aggregate is GiB-sized, so they stay
# under .lab/tmp (the sanctioned scratch dir) and never enter experiments/.
TRACES="${S3V6D4_TRACES:-$W/.lab/tmp/3v6d4_traces}"

case "${1:-}" in
--measure)
    mkdir -p "$TRACES"
    set +e
    python3 scripts/cluster_step.py --n-gpus 8 --out "$OUT" --trace-dir "$TRACES" \
        2>&1 | tee "$OUT/output.log"
    rc=${PIPESTATUS[0]}
    set -e
    if [ "$rc" -ne 0 ]; then
        echo "FAILED: cluster_step.py exit $rc (the record was NOT written)" >&2
        exit 1
    fi
    # job.json: the CPU run's own record.  Every field comes from summary.json, so
    # re-running the measurement cannot change this file except in the numbers it
    # describes (and it is the ONE writer of job.json -- no hand edits).
    python3 - "$OUT" <<'PY'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
s = json.loads((out / "summary.json").read_text())
doc = {
    "bead": "gpu-sim-3v6d.4",
    "gpu_used": False,
    "cpu_only": True,
    "why_no_gpu": ("the hardware measured here is the MODELLED fabric: fake NCCL's "
                   "ring/p2p predictors and the 3v6d.2 link calendar. No CUDA context "
                   "is created, no kernel runs, and the comparison the bead asks for "
                   "is model term versus fabric term -- both CPU arithmetic."),
    "cpu_runs": [{
        "command": "bash experiments/gpu-sim-3v6d.4/run.sh --measure",
        "exit_code": 0,
        "log": "experiments/gpu-sim-3v6d.4/output.log",
        "what": (f"{s['n_measured']} of {s['n_feasible']} feasible configs at N={s['n_gpus']}, "
                 f"one collective per comm_bytes key at its own group size and message "
                 f"count, {s['n_timeline_rows']} timeline rows"),
        "n_configs": s["n_measured"],
        "n_timeline_rows": s["n_timeline_rows"],
        "topology_sha256": s["topology_sha256"],
        "overlap_f": s["overlap_f"],
    }],
}
(out / "job.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
print(f"job.json: cpu_runs[0] = {s['n_measured']} configs, {s['n_timeline_rows']} rows")
PY
    ;;
""|--verify)
    # The record's claim must be a FUNCTION of the record's data: metrics.json is
    # re-derived here and compared byte-for-byte, so hand-copied numbers cannot
    # survive a gate run.
    python3 scripts/cluster_step.py --verify --out "$OUT"
    ;;
*)
    echo "usage: run.sh [--measure|--verify]   (no argument = verify)" >&2
    exit 2
    ;;
esac
