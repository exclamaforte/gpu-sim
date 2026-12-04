#!/usr/bin/env bash
# gpu-sim-tbc7: verify the fix for the cudaSetDevice recursion by running the demo control that broke.
#
# The control is experiments/gpu-sim-7q3w.5/run.sh, UNCHANGED, through the GPU queue. It cannot run in the
# gate (device work), so this script only drives it and says what to compare:
#
#   bash experiments/gpu-sim-tbc7/run.sh
#
# Expected: "NUMERICS RUN OK: exact 2-rank allreduce through genuine NCCL on the modelled IB wire" with 18
# "ASSERT ok" lines. On main before the fix the same control segfaults in cudaSetDevice (coredumpctl 1486361:
# dlsym -> "cudaSetDevice (libcudart.so.13 + 0xf300)" -> +0xf30c repeating).
set -euo pipefail
# One thread per numeric library (tests/test_pin_coverage.py): this arm drives a 2-rank NCCL demo, and the box
# runs under a two-CPU cgroup shared with other labs' suites.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
if [[ "${GPQUEUE_JOB:-0}" != "1" ]]; then
    echo "this runs device work: submit it through the queue, e.g." >&2
    echo "  python3 /home/gabe/Documents/gpqueue/gpqueue.py submit --max-runtime 10m \\" >&2
    echo "      --description 'tbc7 demo control' -- bash experiments/gpu-sim-7q3w.5/run.sh" >&2
    exit 0
fi
exec bash experiments/gpu-sim-7q3w.5/run.sh
