#!/usr/bin/env bash
# gpu-sim-fwc6: recreate the committed budget record, or (--measure) take a new
# measurement into scratch WITHOUT touching the committed one.
#
#   bash run.sh            regenerate metrics.json from the committed
#                          durations.json + policy.json; refuse on byte difference
#   bash run.sh --measure  run one real suite measurement (~26 min) into
#                          .lab/tmp/fwc6-measure-<utc>/ and print how it compares
#
# The record's inputs are committed data (durations.json, policy.json) and its
# output is metrics.json -- a pure function of them. Timings are host-dependent,
# so a re-measurement is REPORTED against the record, never silently used to
# overwrite it: the committed durations name the conditions they were taken
# under in conditions.json (wall_s/load1/idle_pct/mem_available_mb).
set -euo pipefail
# gpu-sim-v5l3: pin the thread caps a timing measurement must not inherit from the
# caller's environment; an unpinned run measures the caller, not the suite.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(dirname "$0")"
REPO="$(cd ../.. && pwd)"

if [[ "${1:-}" == "--measure" ]]; then
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  out="$REPO/.lab/tmp/fwc6-measure-$stamp"
  mkdir -p "$out"
  set +e
  python3 measure_durations.py "$out"
  rc=$?
  set -e
  python3 - "$out" <<'PY'
import json, pathlib, sys
new = json.load(open(pathlib.Path(sys.argv[1]) / "durations.json"))["tests"]
old = json.load(open("durations.json"))["tests"]
def top(d, n=10):
    return sorted(((v[0], k) for k, v in d.items()), reverse=True)[:n]
print("committed top10:", [f"{w:.0f}s {k}" for w, k in top(old)])
print("measured  top10:", [f"{w:.0f}s {k}" for w, k in top(new)])
shared = set(old) & set(new)
print(f"measured {len(new)} tests, record has {len(old)}, shared {len(shared)}")
PY
  echo "new measurement: $out (compare against the committed record; it is NOT overwritten)"
  exit "$rc"
fi

backup="$REPO/.lab/tmp/fwc6-metrics-committed.json"
mkdir -p "$(dirname "$backup")"
# injp: the committed bytes come from HEAD, never from the file on disk. The staleness
# stage runs this mode in a COPY whose declared outputs it has JUST DELETED, so there is
# nothing to back up there -- and the copy must not read the real record either.
git -C "$REPO" show HEAD:experiments/gpu-sim-fwc6/metrics.json > "$backup" 2>/dev/null || : > "$backup"
python3 gen_metrics.py
if cmp -s metrics.json "$backup"; then
  rm -f "$backup"
  echo "PASS: metrics.json is exactly what gen_metrics.py produces from the committed inputs"
else
  echo "FAIL: metrics.json differs from the committed record; restoring it" >&2
  cp -f "$backup" metrics.json
  rm -f "$backup"
  exit 1
fi
