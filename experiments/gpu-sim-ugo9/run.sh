#!/usr/bin/env bash
# gpu-sim-ugo9: the fabric calendar gets the latency-dominated regime switch.
#
# Before: the enforced ring charged ONE hop latency per phase in every regime,
# so at S = 1 MiB (hop_s = 2.6 us < alpha = 5 us) it priced 46.7 us where the
# analytical model prices steps*(alpha + hop) = 106.7 us, a 2.3x-fast calendar.
# After: when hop_s <= alpha_s the phase is reserved as `steps` windows of
# per_step each, paying one alpha per hop -- the analytical form in both
# regimes.  At 50.4 MB nothing moves (hop_s = 126.1 us > alpha).
#
# CPU only: the fake driver and the /dev/shm fabric calendar are the clock.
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

echo "=== build ==="
make -s -B libfakegpu.so libfakenccl.so

echo "=== before/after measurement (before is the tracked mutation, rebuilt) ==="
python3 "$EXP/measure.py" "$EXP"

python3 - "$EXP" <<'EOF'
import json, subprocess, sys
exp = sys.argv[1]
doc = json.load(open(f"{exp}/metrics.json"))
job = {
    "bead": "gpu-sim-ugo9",
    "gpu_used": False,
    "why_no_gpu": "the fake driver and the /dev/shm fabric calendar are the clock; "
                  "no CUDA device, kernel or real NCCL data path is touched.",
    "checks": len(doc["checks"]),
    "all_checks_pass": doc["all_checks_pass"],
    "cpu_runs": [{
        "command": "bash experiments/gpu-sim-ugo9/run.sh",
        "exit_code": 0,
        "log": "experiments/gpu-sim-ugo9/output.log",
        "what": "eight allreduce runs (before/after x 1 MiB, 50.4 MB x 100, 200 Gb/s); "
                "before is the tracked ugo9_missing_switch mutation rebuilt; "
                "measure.py asserts the serialised form at 1 MiB, the gap on the "
                "pre-fix side, and the pipelined form at 50.4 MB",
    }],
}
open(f"{exp}/job.json", "w").write(json.dumps(job, indent=1) + "\n")
print("checks:", len(doc["checks"]), "all pass:", doc["all_checks_pass"])
print("wrote experiments/gpu-sim-ugo9/{metrics.json,job.json}")
EOF
