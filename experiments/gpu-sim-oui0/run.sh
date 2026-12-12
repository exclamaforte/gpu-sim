#!/usr/bin/env bash
# run.sh -- gpu-sim-oui0: the append-only stage's time split, and the shard plan that keeps it honest.
#
#   ./run.sh            VERIFY (what the pre-submit gate runs): plan the shards (no trees, no
#                       pytest) and check the recorded split still matches the committed logs.
#                       Writes nothing, so a gate re-execution cannot dirty the record.
#   ./run.sh --measure  MEASURE: run the stage for real (cold or warm build cache), tee output.log
#                       and rewrite metrics.json from the split line it printed.
#
# CPU only: the stage is a shell/pytest walk.  Nothing here goes through the GPU queue.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# injp: NOTHING here asks git where the tree is. The staleness stage runs
# this mode in a COPY of the artifact (experiments/.c55k-<id>-<pid>/), and a
# root-derived EXP wrote the REAL record while the copy's never appeared.
# EXP is the COPY (this script's dir); ROOT is the tree it sits in -- the
# copy keeps the same depth, so ../.. is still src/ and include/.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
cd "$ROOT"

split_of() {
    # the stage's own one-line report: checkout/build/walk/total
    grep -o "append-only stage: checkout [0-9.]*s build [0-9.]*s.*total [0-9.]*s" "$1" | tail -1
}

case "${1:-}" in
--measure)
    shards="${APPENDONLY_SHARDS:-2}"
    mkdir -p "$EXP/logs"
    APPENDONLY_SHARDS="$shards" bash scripts/run_append_only_stage.sh 2>&1 | tee "$EXP/output.log"
    rc=${PIPESTATUS[0]}
    line="$(split_of "$EXP/output.log")"
    if [ -z "$line" ]; then
        echo "FAILED: the stage printed no split line (rc=$rc)" >&2
        exit 1
    fi
    python3 - "$EXP" "$shards" "$rc" "$line" <<'PY'
import json, re, sys, pathlib
exp, shards, rc, line = pathlib.Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
m = json.loads((exp / "metrics.json").read_text())
nums = {k: float(v) for k, v in re.findall(r"(checkout|build|walk|total) ([0-9.]+)s", line)}
run = {"checkout_s": nums["checkout"], "build_s": nums["build"], "walk_s": nums["walk"],
       "total_s": nums["total"], "shards": shards, "rc": rc,
       "build_cache": "warm" if "warm cache" in line else "cold"}
m["last_measurement"] = run
m["last_measurement_split"] = line
(exp / "metrics.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
print("metrics.last_measurement:", run)
sys.exit(0 if rc == 0 else 1)
PY
    ;;
""|--verify)
    APPENDONLY_DRY=1 APPENDONLY_SHARDS=2 bash scripts/run_append_only_stage.sh
    python3 - "$EXP" <<'PY'
import json, pathlib, re, sys
exp = pathlib.Path(sys.argv[1])
m = json.loads((exp / "metrics.json").read_text())
bad = []
for name, log in (("cold", "logs/cold.log"), ("warm", "logs/warm.log")):
    txt = (exp / log).read_text()
    line = [l for l in txt.splitlines() if l.startswith("append-only stage: checkout")][-1]
    nums = {k: float(v) for k, v in re.findall(r"(checkout|build|walk|total) ([0-9.]+)s", line)}
    for key in ("checkout", "build", "walk", "total"):
        if abs(m[name][key + "_s"] - nums[key]) > 0.05:
            bad.append(f"{name}.{key}: metrics {m[name][key + '_s']} != log {nums[key]}")
    if f"| {m[name]['shards']} shard(s), {m[name]['rows']} rows" not in line:
        bad.append(f"{name}: the split line lost its shard/row suffix")
if bad:
    print("FAIL: metrics.json disagrees with the committed logs:")
    for b in bad:
        print("  " + b)
    sys.exit(1)
print(f"OK: metrics.json matches the committed cold/warm logs "
      f"({m['cold']['total_s']}s / {m['warm']['total_s']}s)")
PY
    ;;
*)
    echo "usage: run.sh [--measure|--verify]" >&2
    exit 2
    ;;
esac
