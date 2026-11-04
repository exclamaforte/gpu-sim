#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
export U5R4_OUT="${U5R4_OUT:-$ROOT/.lab/tmp/qaiu_out}"
case "$U5R4_OUT" in
    "$ROOT"/.lab/tmp/*) ;;
    *) echo "REFUSE: U5R4_OUT must be under $ROOT/.lab/tmp (got '$U5R4_OUT'); refusing to rm -rf it" >&2; exit 2 ;;
esac
rm -rf "$U5R4_OUT"; mkdir -p "$U5R4_OUT"
python3 "$HERE/analyze_power.py" --out "$U5R4_OUT/metrics.json"
python3 - "$U5R4_OUT/metrics.json" "$HERE/metrics.json" <<'PY'
import json,sys
def norm(o):
    o=json.loads(json.dumps(o))
    o.pop("environment",None)
    return o
a=norm(json.load(open(sys.argv[1]))); b=norm(json.load(open(sys.argv[2])))
if a!=b:
    print("METRICS_MISMATCH"); sys.exit(1)
print("METRICS_MATCH")
PY
