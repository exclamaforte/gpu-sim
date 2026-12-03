#!/usr/bin/env bash
# gpu-sim-21no: the multiplier a v2 cell needs to clear the launch floor.
#   run.sh --measure   re-derive metrics.json + output.log from the committed rows (CPU only; the gate's mode)
#   run.sh --verify    re-derive in memory and compare with the committed bytes
#   run.sh --collect   NEW device measurement through gpqueue (needs the device; NOT run by the gate)
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT="$(cd "$HERE/../.." && pwd)"
cd "$WT"
mkdir -p "$WT/.lab/tmp"                 # scratch inside the repo: /tmp is a quota-limited tmpfs (gpu-sim-u6j5)
export TMPDIR="$WT/.lab/tmp"
case "${1:---verify}" in   # NO ARGS = verify: the gate runs this stage with no arguments
  --measure)
    export CUDA_VISIBLE_DEVICES=""
    python3 "$HERE/gen_metrics.py" --write ;;
  --verify)
    export CUDA_VISIBLE_DEVICES=""
    python3 "$HERE/gen_metrics.py" > /dev/null
    python3 - "$HERE" <<'PY'
import sys, pathlib
here = pathlib.Path(sys.argv[1])
import importlib.util
spec = importlib.util.spec_from_file_location("gen_metrics_21no", here / "gen_metrics.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
fresh = mod.build()
import json
have = json.loads((here / "metrics.json").read_text())
if have != fresh:
    print("FAIL: metrics.json is not what the committed rows derive"); sys.exit(1)
print("OK: metrics.json reproduces from the committed rows")
PY
    ;;
  --collect)
    bash scripts/gpu_run.sh 10m -L "21no: collect" -- \
      python3 "$HERE/bench.py" --collect --out "$HERE/rows.jsonl"
    bash scripts/gpu_run.sh 10m -L "21no: collect inner" -- \
      python3 "$HERE/bench_inner.py" --collect --out "$HERE/rows_inner.jsonl" ;;
  *) echo "usage: run.sh [--measure|--verify|--collect]" >&2; exit 2 ;;
esac
