#!/usr/bin/env bash
# gpu-sim-en2g: freshness must be a CONTENT question, so a land (which rewrites sources with the bytes
# they already had) can pass, and a FAILED land cannot leave main stale.
#
#   run.sh            verify (writes the tree back): cases A-D below, then the guard tests.
#   run.sh --measure  the same, recorded into output.log + metrics.json.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WT="$(cd "$HERE/../.." && pwd)"
cd "$WT"

# gpu-sim-v5l3: the five BLAS/OpenMP pins every experiments/*/run.sh must export.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

mode="${1:-}"
if [ "$mode" = "--measure" ]; then
    exec > >(tee "$HERE/output.log") 2>&1
fi

restore() { git checkout -- src/fakegpu_fabric.c 2>/dev/null || true; }
trap 'restore; make libfakegpu.so >/dev/null 2>&1 || true' EXIT

echo "== A: the tree as it is (after make) -- must be FRESH"
make libfakegpu.so >/dev/null 2>&1 || true
A=stale; python3 scripts/check_libfakegpu_fresh.py >/dev/null 2>&1 && A=fresh; echo "caseA=$A"

echo "== B: a land-style rewrite of src/fakegpu_fabric.c (identical bytes, mtime now) -- must still be FRESH"
cp -f src/fakegpu_fabric.c src/.fab.tmp
mv -f src/.fab.tmp src/fakegpu_fabric.c
touch src/fakegpu_fabric.c
B=stale; python3 scripts/check_libfakegpu_fresh.py >/dev/null 2>&1 && B=fresh; echo "caseB=$B"
echo "   (this is the clause that keeps a FAILED land from poisoning main: same bytes, no rebuild needed)"

echo "== C: a real edit -- must be STALE, by content"
printf '\n/* en2g: a real edit */\n' >> src/fakegpu_fabric.c
C=fresh; python3 scripts/check_libfakegpu_fresh.py >/dev/null 2>&1 || C=stale; echo "caseC=$C"

echo "== D: after make -- must be FRESH again (the property still bites and is still satisfiable)"
make libfakegpu.so >/dev/null 2>&1 || true
D=stale; python3 scripts/check_libfakegpu_fresh.py >/dev/null 2>&1 && D=fresh; echo "caseD=$D"
restore; make libfakegpu.so >/dev/null 2>&1 || true
E=stale; python3 scripts/check_libfakegpu_fresh.py >/dev/null 2>&1 && E=fresh; echo "caseE=$E"

echo "== F: the guard's own tests -- must be 8 passed"
F="$(python3 -m pytest tests/test_libfakegpu_freshness.py -q -p no:cacheprovider 2>&1 | tail -1 || true)"
printf '%s\n' "$F"
caseF="$(printf '%s\n' "$F" | sed -n 's/^\([0-9]\+\) passed.*/\1/p')"
echo "caseF=${caseF:-0}passed"

echo "== G: the embedded hash is in the library and names the sources on disk"
echo "embedded=$(strings libfakegpu.so | sed -n 's/^GPUSIM_SRCS_SHA=\([0-9a-f]\{12\}\).*/\1/p' | head -1)"

if [ "$mode" = "--measure" ]; then
    python3 "$HERE/make_metrics.py" --write
else
    python3 "$HERE/make_metrics.py" --verify
fi
