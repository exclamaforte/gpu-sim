#!/usr/bin/env bash
# gpu-sim-4r9k: admission/thresholds re-derived under the live contract (gpu-sim-fl42).
#   run.sh --measure   regenerate decision_table.json + ac3_table.json + metrics.json + output.log
#                      from the committed rows (measured_gemm.jsonl is the GPU job's raw row input;
#                      its stored_* columns are provenance-only, never live admission inputs)
#   run.sh --verify    re-derive in memory and compare the committed outputs (default; --check is an alias)
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
mkdir -p "$ROOT/.lab/tmp/4r9k"
export TMPDIR="$ROOT/.lab/tmp/4r9k"

# --- The assertion IS the re-derivation, not a stored-column count (gpu-sim-fl42) -------------
# Reads only raw columns (kernel_us / within_std_us / size / grid), derives residual via
# measure.nearest_residual(size) (RESIDUAL_US = 1.184 us), and prints the count it reports while
# keeping the deleted size table's 24/24 labelled BEFORE (6ofy's BEFORE-row pattern).
python3 - "$ROOT" "$HERE" << 'PY'
import json, sys
root = sys.argv[1]
sys.path.insert(0, root)
sys.path.insert(0, root + "/experiments/gpu-sim-8zqr")
from measure import gate_decision, nearest_residual, RESIDUAL_US, LAUNCH_FACTOR
from scripts.grid_limits import grid_capped
rows = [json.loads(l) for l in open(sys.argv[2] + "/measured_gemm.jsonl") if l.strip()]
live = before = old_gate = 0
moved = []
for r in rows:
    assert "residual_us" not in r, "stored residual_us must be deleted or labelled provenance-only"
    assert "stored_residual_us_provenance_only" in r
    kernel_us, within = r["kernel_us"], r["within_std_us"]
    cb = r["family"] in ("gemm_naive", "matmul")
    gc = bool(grid_capped(r["grid"]))
    residual = nearest_residual(r["size"])
    thr = LAUNCH_FACTOR * residual if (cb and residual > 0) else (
        LAUNCH_FACTOR * max(within, residual) if (within > 0 or residual > 0) else 0.0)
    usable = (kernel_us >= thr) and (not gc) and (kernel_us > 0)
    gu, gthr, ggc, greason = gate_decision(r)
    assert gu == usable and ggc == gc and abs(gthr - thr) < 1e-9, r["build_idx"]
    stored = r["stored_residual_us_provenance_only"]
    bthr = LAUNCH_FACTOR * stored if (cb and stored > 0) else (
        LAUNCH_FACTOR * max(within, stored) if (within > 0 or stored > 0) else 0.0)
    busable = (kernel_us >= bthr) and (not gc) and (kernel_us > 0)
    live += int(usable); before += int(busable)
    old_gate += int(bool(r["stored_target_usable_provenance_only"]))
    if usable != busable:
        moved.append((r["build_idx"], greason))
print("re-derived live contract RESIDUAL_US=%.3f: LIVE usable %d/%d; old gate %d/%d; "
      "BEFORE (superseded deleted size table) %d/%d labelled; moved cells: %s"
      % (RESIDUAL_US, live, len(rows), old_gate, len(rows), before, len(rows), moved))
assert live == 20 and before == 24 and old_gate == 0, (live, before, old_gate)
assert [m[0] for m in moved] == [0, 1, 2, 3] and all(m[1] == "below_threshold" for m in moved), moved
PY

cd "$HERE"
case "${1:---verify}" in
  --measure)
      python3 ./gen_decision_table.py --write > /dev/null
      python3 ./gen_ac3.py --write > /dev/null
      python3 ./gen_metrics.py --write | sed "s|$ROOT|<repo>|g" | tee output.log
      ;;
  --verify|--check)
      python3 ./gen_decision_table.py
      python3 ./gen_ac3.py
      python3 ./gen_metrics.py --check
      ;;
  *) echo "usage: run.sh [--measure|--verify|--check]" >&2; exit 2 ;;
esac
