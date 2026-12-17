#!/usr/bin/env bash
# gpu-sim-a71c: re-derive this artifact's record from the branch's own arms.
#
# The record is the ARM TABLE, and it is produced by two families of arms that both
# run live on this tree:
#
#   * the REAL-TREE arms -- rework/run_arms.sh runs the real checker
#     (scripts/check_metrics_staleness.py) against the REAL experiments/gpu-sim-ae2v
#     tree, whose metrics.json declares itself historical (measured_at 3169b308).
#     Each arm asserts its exit status AND the sentence the checker prints, and
#     asserts the restore after every arm;
#   * the IN-PROCESS arms -- the 19 arms in tests/test_a71c_staleness_scope.py.
#
# derive_metrics.py turns the run into metrics.json (arm table, the 19 unit arms, the
# artifact's measured_at, and the record sha256 checked against the declaration).
#
# THIS SCRIPT WRITES ITS RECORD. The gate's jeb.2 stage re-executes
# `bash experiments/<id>/run.sh` with no args and compares metrics.json before/after;
# a script that writes nothing passes that comparison by construction (gpu-sim-yq4z,
# 110 shards committed while the tree had 112). So the bytes are written here and then
# compared with the committed record: equal -> exit 0; different -> exit 1 with the
# remedy (commit the regenerated file; never hand-copy a number).
#
# Deterministic by design: no commit sha and no clock goes into the record. The
# code-under-test sha lives in rework/arms.log, written by the driver at the commit
# it names. CPU only: the checker walks a git tree; no CUDA device is touched.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)" || exit 2
cd "$root" || exit 2
art="$here"   # injp: the COPY, not $root/experiments (which is the real record)

scratch="$(mktemp -d "${TMPDIR:-/var/tmp}/a71c-artifact-XXXXXX")" || exit 2
trap 'rm -rf "$scratch"' EXIT

echo "=== real-tree arms: the checker against the REAL experiments/gpu-sim-ae2v tree ==="
bash "$art/rework/run_arms.sh" >"$scratch/arms.log" 2>&1
arms_rc=$?
tail -n 3 "$scratch/arms.log"

echo "=== in-process arms: tests/test_a71c_staleness_scope.py ==="
( cd tests && python3 -m unittest test_a71c_staleness_scope ) >"$scratch/unit.log" 2>&1
unit_rc=$?
tail -n 3 "$scratch/unit.log"

echo "=== derive metrics.json from the run that just happened (never typed) ==="
python3 "$art/derive_metrics.py" "$scratch/arms.log" "$scratch/unit.log" \
    --metrics "$scratch/metrics.json" --transcript "$scratch/output.log"
der_rc=$?

committed="$scratch/committed.json"
if [ -f "$art/metrics.json" ]; then cp "$art/metrics.json" "$committed"; else : >"$committed"; fi
cp "$scratch/metrics.json" "$art/metrics.json"
cp "$scratch/output.log" "$art/output.log"
cat "$scratch/output.log"

if [ ! -s "$committed" ]; then
  echo
  echo "RESULT: first record written to $art/metrics.json; commit it"
  exit 0
fi
if cmp -s "$committed" "$art/metrics.json"; then
  same=1
else
  same=0
fi
if [ "$arms_rc" -ne 0 ] || [ "$unit_rc" -ne 0 ] || [ "$der_rc" -ne 0 ]; then
  echo
  echo "RESULT: FAILED (arms rc=$arms_rc, unit rc=$unit_rc, derive rc=$der_rc);"
  echo "        the regenerated metrics.json records the failure -- do not land it as a pass"
  exit 1
fi
if [ "$same" -ne 1 ]; then
  echo
  echo "RESULT: metrics.json CHANGED under re-derivation: commit the regenerated file"
  echo "        (a hand-copied number is the defect this artifact exists to catch)"
  exit 1
fi
echo
echo "RESULT: metrics.json reproduced (bytes match the committed record)"
