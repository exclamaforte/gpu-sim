#!/usr/bin/env bash
# gpu-sim-vg7i: re-derive the switch-aware spine-leaf record from THIS tree (CPU-only: the properties are
# analytical -- a spec and a path search -- so no device is involved and no clock enters the record).
#   run.sh --measure   regenerate metrics.json + output.log in place (the declared measuring mode)
#   run.sh [--verify]  re-derive and compare with the committed bytes (the DEFAULT: the pre-submit runs run.sh
#                      with no arguments, so the no-arg path must succeed and print its verdict)
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""     # CPU-only BY CONSTRUCTION: the mode cannot submit a queue job
export TMPDIR="$PWD/.lab/tmp/vg7i-tmp"    # /tmp is a quota-limited tmpfs here (gpu-sim-u6j5)
mkdir -p "$TMPDIR"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:---verify}" in
  --measure) python3 "$HERE/gen_metrics.py" --write ;;
  --verify)
    python3 - "$HERE" <<'PY'
import importlib.util, json, sys
from pathlib import Path
here = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("vg7i_gen", here / "gen_metrics.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
fresh = json.loads(json.dumps(mod.build()))
have = json.loads((here / "metrics.json").read_text())
if fresh != have:
    print("FAIL: metrics.json is not what this tree derives"); sys.exit(1)
print("OK: metrics.json reproduces from this tree (%d instances, 3 acceptance measurements)"
      % len(have["instances"]))
PY
    ;;
  *) echo "usage: run.sh [--measure|--verify]" >&2; exit 2 ;;
esac
