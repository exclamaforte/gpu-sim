#!/usr/bin/env bash
# gpu-sim-ae2v: TIME comes from the fabric model, not the host clock.
#
# One DDP allreduce (the 12.6M-param gradient bucket) runs through fake NCCL
# over a one-rank-per-node NIC ring built from D1.  Two D1 variants, identical
# except the per-NIC line rate (800 -> 1600 Gb/s), are run under both the
# analytical ring model and the fabric-calendar enforcement:
#
#   - the analytical prediction halves when the line rate doubles (A6 item 1);
#   - the enforcement's time does NOT halve, because it pays the hop latency
#     per 1 MiB packet -- recorded as the measured finding (A6 item 2 fails).
#
# CPU-only: the fake driver and the /dev/shm fabric are the clock; no CUDA
# device is touched, so this never enters the GPU queue.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
# injp: NOTHING here asks git where the tree is. The staleness stage runs
# this mode in a COPY of the artifact (experiments/.c55k-<id>-<pid>/), and a
# root-derived EXP wrote the REAL record while the copy's never appeared.
# EXP is the COPY (this script's dir); ROOT is the tree it sits in -- the
# copy keeps the same depth, so ../.. is still src/ and include/.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
cd "$ROOT"
OUT="$ROOT/.lab/tmp/ae2v-run"
rm -rf "$OUT"
mkdir -p "$OUT"

echo "=== build (libfakegpu.so, libfakenccl.so) ==="
make -s libfakegpu.so libfakenccl.so

echo "=== D1 variants (only the per-NIC line rate differs) ==="
python3 "$EXP/spec.py" "$OUT" | tee "$OUT/spec.json"

echo "=== allreduce runs (one process, nranks=8, rank 0) ==="
: > "$OUT/runs.jsonl"
for variant in base doubled; do
    for mode in analytical legacy; do
        python3 "$EXP/probe.py" --spec "$OUT/d1_${variant}.json" --mode "$mode" \
            --outdir "$OUT" --tag "${variant}-${mode}" >> "$OUT/runs.jsonl"
    done
done
python3 - <<EOF
import json
for line in open("$OUT/runs.jsonl"):
    r = json.loads(line)
    print("%-18s pred=%.9f enf=%.9f delta=%8.3f%% regime=%s" % (
        r["tag"], r["predicted_s"], r["enforced_s"], r["delta_pct"], r["regime"]))
EOF

echo "=== assertions + metrics ==="
python3 "$EXP/check.py" --runs "$OUT/runs.jsonl" --spec "$OUT/spec.json" \
    --out "$EXP/metrics.json" | tee "$OUT/verdict.json"

python3 - "$OUT" "$EXP" <<'EOF'
import json, sys
from datetime import datetime, timezone
out, exp = sys.argv[1], sys.argv[2]
doc = json.load(open(f"{exp}/metrics.json"))
job = {
    "bead": "gpu-sim-ae2v",
    "gpu_used": False,
    "why_no_gpu": "the fake driver and the /dev/shm fabric calendar are the clock; "
                  "no CUDA device, kernel or NCCL over InfiniBand is touched. "
                  "A queue slot would be idle, so this is CPU-only.",
    "cpu_runs": [{
        "command": "bash experiments/gpu-sim-ae2v/run.sh",
        "exit_code": 0,
        "log": "experiments/gpu-sim-ae2v/output.log",
        "what": "four allreduce runs (base/doubled x analytical/legacy) at the DDP "
                "gradient payload, then check.py assertions and metrics.json",
    }],
}
open(f"{exp}/job.json", "w").write(json.dumps(job, indent=1) + "\n")
print("wrote experiments/gpu-sim-ae2v/{metrics.json,job.json}")
print("A6 status:", doc["a6"]["status"], "--", doc["a6"]["claim"])
print("ratio analytical predicted: %.4f  enforced: %.4f" % (
    doc["ratios"]["analytical_predicted"], doc["ratios"]["analytical_enforced"]))
print("enforcement latency charges: %d (cap %.1f GB/s)" % (
    doc["a6"]["mechanism"]["latency_charges"],
    doc["a6"]["mechanism"]["cap_gbs_from_latency"]))
EOF
