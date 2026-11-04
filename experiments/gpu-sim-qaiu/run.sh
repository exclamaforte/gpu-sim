#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# gpu-sim-qaiu: effective-n audit + 3-replicate power attempt for u5r4's
# divergent_branch size-scaling arm.
#
# RESULT (see metrics.json): the arm's 56 rows are 5 distinct configurations
# repeated 11-12x, and only ONE of the five (n=16M) passes the per-row gate on
# a supermajority of its repeats. So more replicates cannot add power: the arm
# has n_eff = 1 usable configuration, not 43 usable rows.
#
# The build is u5r4's (experiments/gpu-sim-u5r4/build_div_sizescale). It is
# REUSED, not rebuilt, so these numbers are the same experiment as the landed
# arm. If the build is missing, rebuild it first:
#   python3 experiments/gpu-sim-u5r4/build_sizescale.py
# (That rebuild is deterministic in its spec set: 56 specs with identical
# kernel/grid/block/args/source, verified before the replicates were taken.)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BUILD="$ROOT/experiments/gpu-sim-u5r4/build_div_sizescale"
MEASURE="$ROOT/experiments/gpu-sim-8zqr/measure.py"

if [ ! -f "$BUILD/manifest.json" ]; then
    echo "missing build: $BUILD" >&2
    echo "rebuild with: python3 experiments/gpu-sim-u5r4/build_sizescale.py" >&2
    exit 2
fi

# Three independent runs of the SAME build = three replicates. measure.py
# resumes per (family, build_idx) into --out, so a fresh file per replicate is
# what makes them independent measurements rather than continuations.
for r in 1 2 3; do
    OUT="$HERE/measured_power_r$r.jsonl"
    if [ -s "$OUT" ]; then
        echo "replicate r$r already present ($(wc -l < "$OUT") rows), skipping"
        continue
    fi
    "$ROOT/scripts/gpu_run.sh" 600s --log "$HERE/replicate$r.log" -- \
        python3 "$MEASURE" --build-dir "$BUILD" --out "$OUT"
done

python3 "$HERE/analyze_power.py" --out "$HERE/metrics.json"
echo "ANALYSIS_DONE $HERE/metrics.json"
