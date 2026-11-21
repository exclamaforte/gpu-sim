#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ROOT="$(pwd)"
EXP="$ROOT/experiments/gpu-sim-43hn"
SCRATCH="$ROOT/.lab/tmp/43hn_out"
mkdir -p "$SCRATCH"
make >/dev/null 2>&1
python3 "$EXP/collect_table.py" "$SCRATCH/contention_table.json"
diff -u "$EXP/contention_table.json" "$SCRATCH/contention_table.json"
echo "OK: contention table reproducible (72 rows)"
