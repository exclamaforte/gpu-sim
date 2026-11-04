#!/bin/bash
# qaiu: three SEQUENTIAL power replicates through the gpqueue, one measure.py per rep.
#
# The earlier job.json recorded three direct invocations with job_id null, which the
# gate refuses: a GPU measurement needs queue provenance (job id, exit code, log).
# Running them from a single queued job makes the sequentiality structural as well --
# each rep starts only after the previous one exits.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BUILD="$ROOT/experiments/gpu-sim-u5r4/build_div_sizescale"
for rep in 1 2 3; do
  echo "=== replicate $rep start $(date -u +%FT%TZ) ==="
  # Fresh file per rep: measure.py only measures specs it has not already recorded
  # (it appends "new rows"), so leaving the old rows in place would measure nothing.
  rm -f "$HERE/measured_power_r${rep}.jsonl"
  python3 "$ROOT/experiments/gpu-sim-8zqr/measure.py" --build-dir "$BUILD" \
      --out "$HERE/measured_power_r${rep}.jsonl"
  echo "=== replicate $rep done $(date -u +%FT%TZ) ==="
done
echo "QAIU_REPLICATES_DONE"
