#!/usr/bin/env bash
# run.sh -- gpu-sim-hqxw: the plugin must give the fabric the link table its topology describes.
#
#   ./run.sh            VERIFY (what the pre-submit gate runs): re-collect the four sizes into
#                       .lab/tmp and diff them against the committed rows.json.  Writes nothing
#                       under experiments/, so a gate re-execution cannot dirty the record.
#   ./run.sh --measure  MEASURE: the same collection, plus output.log, job.json and metrics.json
#                       derived from rows.json (one writer per file, no hand edits).
#
# CPU ONLY: the "hardware" is the modelled fabric; no CUDA context is created, so nothing here
# goes through the GPU queue.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(git rev-parse --show-toplevel)"
ROOT="$(pwd)"
EXP="$ROOT/experiments/gpu-sim-hqxw"
SCRATCH="$ROOT/.lab/tmp/hqxw_run"

collect() {
    make >/dev/null 2>&1
    bash experiments/gpu-sim-m3d.8/build.sh >/dev/null 2>&1
    python3 "$EXP/measure.py" "$SCRATCH/rows.json"
}

case "${1:-}" in
--measure)
    mkdir -p "$SCRATCH"
    set +e
    collect 2>&1 | tee "$EXP/output.log"
    rc=${PIPESTATUS[1]}
    set -e
    if [ "$rc" -ne 0 ]; then
        echo "FAILED: collection exit $rc (the record was NOT written)" >&2
        exit 1
    fi
    cp "$SCRATCH/rows.json" "$EXP/rows.json"
    python3 - "$EXP" <<'PY'
import json, sys, pathlib
exp = pathlib.Path(sys.argv[1])
d = json.loads((exp / "rows.json").read_text())
rows = d["rows"]
bad = [r for r in rows if r["transfer_failures"] or r["exit_codes"] != [0, 0]]
ms = {
    "what": ("one 2-rank allreduce per size through the m3d.8 net plugin WITH a topology, so "
             "the per-link path runs; the defect this bead fixes made every one of these "
             "refuse with EINVAL at every size, not only above 1 MiB"),
    "link": d["link"],
    "sizes": [r["size_bytes"] for r in rows],
    "isends_per_rank": sorted({r["isends_per_rank"] for r in rows}),
    "chunk_bytes": {str(r["size_bytes"]): r["chunk_bytes"] for r in rows},
    "distinct_digests": sorted({r["distinct_digests"] for r in rows}),
    "delay_us": {str(r["size_bytes"]): r["delay_us"] for r in rows},
    "delay_model_us": {str(r["size_bytes"]): r["expected_delay_us"] for r in rows},
    "delay_matches_model": all(abs(r["delay_us"] - r["expected_delay_us"]) < 0.01 for r in rows),
    "transfer_failures": sum(r["transfer_failures"] for r in rows),
    "rows_with_failures": len(bad),
    "gate": ("UNVERIFIABLE FOR THIS TIP: handle none; this metrics.json is written by the "
             "measurement that produced rows.json and cannot name the tip it will be committed "
             "under; the pre-submit harness runs scripts/gate.sh --fast at that tip; delta "
             "unavailable for that reason"),
}
(exp / "metrics.json").write_text(json.dumps(ms, indent=2, sort_keys=True) + "\n")
job = {
    "bead": "gpu-sim-hqxw",
    "gpu_used": False,
    "cpu_only": True,
    "why_no_gpu": ("the hardware measured is the MODELLED fabric: the plugin's per-link path, "
                   "the fabric calendar and NCCL's own chunking. No CUDA context is created and "
                   "no kernel runs."),
    "cpu_runs": [{
        "command": "bash experiments/gpu-sim-hqxw/run.sh --measure",
        "exit_code": 0,
        "log": "experiments/gpu-sim-hqxw/output.log",
        "what": (f"{len(rows)} sizes from {rows[0]['size_bytes']} to {rows[-1]['size_bytes']} "
                 f"bytes, 2 ranks, per-link delay accounted"),
        "n_rows": len(rows),
        "transfer_failures": ms["transfer_failures"],
    }],
}
(exp / "job.json").write_text(json.dumps(job, indent=2, sort_keys=True) + "\n")
print(f"metrics+job: {len(rows)} rows, failures={ms['transfer_failures']}, "
      f"delay_matches_model={ms['delay_matches_model']}")
PY
    ;;
""|--verify)
    mkdir -p "$SCRATCH"
    collect >/dev/null
    diff -u "$EXP/rows.json" "$SCRATCH/rows.json"
    echo "OK: rows reproducible ($(python3 -c "import json;print(len(json.load(open('$EXP/rows.json'))['rows']))") sizes)"
    ;;
*)
    echo "usage: run.sh [--measure|--verify]" >&2
    exit 2
    ;;
esac
