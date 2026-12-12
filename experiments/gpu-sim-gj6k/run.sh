#!/usr/bin/env bash
# gpu-sim-gj6k: the fabric-calendar enforcement is now pipelined.
#
# Before: the NCCL enforcement loop charged the 5 us hop latency per 1 MiB
# packet (602 charges at 8 ranks x 50.4 MB), so an 8-node ring could not see a
# doubled line rate (ratio 0.815).
# After: each ring phase reserves one contiguous window (one latency + the
# phase's traffic at the link rate), so the ratio is 0.5028 and the absolute
# equals 2*(n-1)/n*S/bw + 2*latency.
#
# CPU only: the fake driver and the /dev/shm fabric calendar are the clock.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
# injp: EXP is THIS script's dir (the COPY the staleness stage runs in);
# ROOT is the tree that copy sits in (same depth, so src/ resolves).
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
cd "$ROOT"

echo "=== build ==="
make -s -B libfakegpu.so libfakenccl.so

echo "=== before/after measurement (before is the tracked mutation, rebuilt) ==="
python3 "$EXP/measure.py" "$EXP"

python3 - "$EXP" <<'EOF'
import json, sys
exp = sys.argv[1]
doc = json.load(open(f"{exp}/metrics.json"))
job = {
    "bead": "gpu-sim-gj6k",
    "gpu_used": False,
    "why_no_gpu": "the fake driver and the /dev/shm fabric calendar are the clock; "
                  "no CUDA device, kernel or real NCCL data path is touched.",
    "cpu_runs": [{
        "command": "bash experiments/gpu-sim-gj6k/run.sh",
        "exit_code": 0,
        "log": "experiments/gpu-sim-gj6k/output.log",
        "what": "four allreduce runs (before/after x 800/1600 Gb/s) at the DDP "
                "gradient payload; before is the tracked per-packet mutation rebuilt; "
                "measure.py asserts the ratios and the absolute formula",
    }],
}
open(f"{exp}/job.json", "w").write(json.dumps(job, indent=1) + "\n")
print("ratios before/after:", doc["ratios"])
print("wrote experiments/gpu-sim-gj6k/{metrics.json,job.json}")
EOF
