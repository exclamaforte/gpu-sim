#!/usr/bin/env bash
# gpu-sim-n7tp: the device entry point.  The measurement needs the GPU, so the real runs go through the
# queue (scripts/gpu_run.sh) with GPUSIM_WIRE_ACCOUNTING=1; this script is that invocation, and the record
# is derived from the committed captures with no device (gen_metrics.py).
#
#   bash experiments/gpu-sim-n7tp/run.sh            # derive the record from raw/ (CPU, no device)
#   bash experiments/gpu-sim-n7tp/run.sh --device   # queue one arm with accounting on
set -euo pipefail
# gpu-sim-v5l3 pin convention: the five thread-count pins, so a re-run cannot be moved by the host default.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
if [[ "${1:-}" == "--device" ]]; then
    arm="${ARM:-1to1}"
    out="$HERE/raw/wire-$arm.jsonl"
    exec "$ROOT/scripts/gpu_run.sh" 10m -L "n7tp $arm wire accounting" -- \
        bash -c "export GPUSIM_DEVICE_RUN=1 ARM=$arm GPUSIM_WIRE_ACCOUNTING=1 GPUSIM_WIRE_ACCOUNTING_OUT='$out'; bash $ROOT/experiments/gpu-sim-9pa0/run.sh"
fi
exec python3 "$HERE/gen_metrics.py" "$@"
