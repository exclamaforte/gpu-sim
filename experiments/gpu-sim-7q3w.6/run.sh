#!/usr/bin/env bash
# gpu-sim-7q3w.6: the canonical entry point the artifact contract asks for.  The work is CPU-only (see
# job.json: why_no_gpu), and run_cpu.sh builds the fake driver, the shim and the contract binary in a
# scratch dir and asserts the dmabuf contract.  Kept as a wrapper so the artifact has the standard name
# and output.log is exactly `bash run.sh`.
set -euo pipefail
# gpu-sim-v5l3 pin convention: pin the BLAS/OpenMP thread counts so a re-run of this arm cannot be moved by
# whatever the host's thread default happens to be (tests/test_pin_coverage.py requires all five).
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
exec bash "$(dirname "$0")/run_cpu.sh"
