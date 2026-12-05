#!/usr/bin/env bash
# gpu-sim-7q3w.6: the canonical entry point the artifact contract asks for.  The work is CPU-only (see
# job.json: why_no_gpu), and run_cpu.sh builds the fake driver, the shim and the contract binary in a
# scratch dir and asserts the dmabuf contract.  Kept as a wrapper so the artifact has the standard name
# and output.log is exactly `bash run.sh`.
set -euo pipefail
exec bash "$(dirname "$0")/run_cpu.sh"
