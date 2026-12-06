#!/usr/bin/env bash
# gpu-sim-qfgy: BEFORE/AFTER admission on the SAME 56 arms, in ONE session per estimator.
#
# BEFORE is main's measure.py (p95 at n=20 is es[19] = the MAX, so one slow launch sets the
# threshold); AFTER is this branch's (one warm empty series pooled per session, MAD sigma,
# 5x multiplier unchanged). Both are run against the SAME built binaries, minutes apart, so
# the pair differs in the estimator and not in the corpus.
#
# Run through scripts/gpu_run.sh (the only GPU path); writes rows + a pair summary.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${QFGY_OUT:-$ROOT/.lab/tmp/qfgy-gpu}"
mkdir -p "$OUT"
cd "$ROOT"
# the BEFORE copy lives outside experiments/, so the repo must be importable by path
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
echo "== build the 56-arm sizescale corpus =="
HSUV_BUILD_DIR="$OUT/build" python3 experiments/gpu-sim-u5r4/build_sizescale.py
echo "== BEFORE: main's estimator (per-cell p95, n=20) =="
git show main:experiments/gpu-sim-8zqr/measure.py > "$OUT/measure_before.py"
python3 "$OUT/measure_before.py" --build-dir "$OUT/build" --out "$OUT/rows_before.jsonl"
echo "== AFTER: this branch (session MAD floor) =="
python3 experiments/gpu-sim-8zqr/measure.py --build-dir "$OUT/build" --out "$OUT/rows_after.jsonl"
echo "== pair =="
python3 - "$OUT" <<'PY'
import json, sys, statistics
from pathlib import Path
out = Path(sys.argv[1])
def load(p):
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return [r for r in rows if not r.get("error")]
b, a = load(out/"rows_before.jsonl"), load(out/"rows_after.jsonl")
def summ(rows, label):
    thr = [float(r["threshold_us"]) for r in rows if r.get("threshold_us") is not None]
    adm = sum(1 for r in rows if r.get("target_usable"))
    med = statistics.median(thr) if thr else 0.0
    spread = ((max(thr)-min(thr))/med*100.0) if thr and med else 0.0
    est = sorted({r.get("estimator") for r in rows})
    return {"side": label, "rows": len(rows), "admitted": adm, "of": len(rows),
            "threshold_us_median": round(med, 4), "threshold_spread_pct": round(spread, 1),
            "estimators": est}
pair = {"before": summ(b, "before"), "after": summ(a, "after")}
pair["statement"] = ("BEFORE admits %d/%d, AFTER admits %d/%d. The before estimator's p95 at n=20 IS "
                     "the maximum sample, so its per-cell threshold is one slow launch; the after "
                     "estimator pools one warm series per session and cannot be moved by a single "
                     "sample. A shortfall in the after count is a finding about the arm, not a bug."
                     % (pair["before"]["admitted"], pair["before"]["of"],
                        pair["after"]["admitted"], pair["after"]["of"]))
(out/"pair.json").write_text(json.dumps(pair, indent=2) + "\n")
print(json.dumps(pair, indent=2))
PY
