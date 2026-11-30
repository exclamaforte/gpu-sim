#!/usr/bin/env bash
# gpu-sim-m3q6: the ledger parity fix, checked the way the gate checks it (CPU only).
#
#   run.sh            verify (writes nothing): the two readers agree, the archived row is in
#                     neither set, a deleted flat row is still caught, and the REAL walk over
#                     this tree reports no loss while als2's archived row sits in the base.
#   run.sh --measure  same checks, plus the failing-before/passing-after pair recorded into
#                     experiments/gpu-sim-m3q6/plant.log (the pre-fix rule restored in place,
#                     the tests must fail, then restored from the backup).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WT="$(cd "$HERE/../.." && pwd)"
cd "$WT"

# gpu-sim-v5l3: the five BLAS/OpenMP pins every experiments/*/run.sh must export.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

mode="${1:-}"
python3 -m pytest tests/test_m3q6_ledger_rows.py tests/test_m3q6_ledger_recursion.py tests/test_m3q6_ledger_walk.py -q
python3 scripts/check_append_only.py --no-ledger-replay | tail -1
python3 "$HERE/make_metrics.py" --verify

if [ "$mode" = "--measure" ]; then
    cp scripts/ledger_rows.py "$HERE/.backup.py"
    trap 'cp "$HERE/.backup.py" scripts/ledger_rows.py; rm -f "$HERE/.backup.py"' EXIT
    python3 - <<'PY'
import pathlib
p = pathlib.Path("scripts/ledger_rows.py")
s = p.read_text()
old = ('    parts = path.split("/")\n'
       '    return (len(parts) == 3 and parts[0] == "tests" and parts[1] == "fs2y_ledger.d"\n'
       '            and parts[2].endswith(".json"))')
assert old in s, "the row rule moved; the plant below is stale"
p.write_text(s.replace(old, '    return path.endswith(".json")   # PRE-FIX', 1))
PY
    # every command in the plant half is EXPECTED to fail; `|| true` keeps set -e from
    # aborting before the pair is recorded (the exit status of the whole mode is decided by
    # the restored half below, not by the failures this mode deliberately provokes)
    { echo "== pre-fix rule restored: the tests must FAIL =="
      python3 -m pytest tests/test_m3q6_ledger_recursion.py tests/test_m3q6_ledger_rows.py -q 2>&1 | tail -8 || true
      echo "== the REAL walk is INSENSITIVE to this defect, and the point is worth stating: =="
      echo "== tests/fs2y_ledger_meta.json retires als2_fixture_shape, and check_ledger()     =="
      echo "== subtracts the retired set BEFORE comparing, so on this tree the recursive      =="
      echo "== base read never reaches the comparison.  The red half above is the scratch     =="
      echo "== repo, where the archived row has no meta entry -- which is the state every     =="
      echo "== reviewer's first attempt at a retirement is in.                                =="
      python3 scripts/check_append_only.py --no-ledger-replay --dirty-ok 2>&1 | tail -1 || true
    } | tee "$HERE/plant.log"
    cp "$HERE/.backup.py" scripts/ledger_rows.py
    rm -f "$HERE/.backup.py"
    trap - EXIT
    { echo "== rule restored: the same checks must PASS =="
      python3 -m pytest tests/test_m3q6_ledger_recursion.py tests/test_m3q6_ledger_rows.py -q 2>&1 | tail -2
      python3 scripts/check_append_only.py --no-ledger-replay --dirty-ok 2>&1 | tail -1
    } | tee -a "$HERE/plant.log"
fi
