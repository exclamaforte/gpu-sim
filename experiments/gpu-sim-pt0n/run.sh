#!/usr/bin/env bash
# gpu-sim-pt0n: the spawn guard must judge a COMMAND LINE, not a token that looks like a binary.
#
#   run.sh            verify (writes nothing): the guard passes on this tree with no allowlist entry,
#                     the two measured false-positive lines are NOT spawns, and a real spawn in the
#                     same file still is.
#   run.sh --measure  the same, recording the four cases into output.log and the derived numbers into
#                     metrics.json.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WT="$(cd "$HERE/../.." && pwd)"
cd "$WT"

# gpu-sim-v5l3: the five BLAS/OpenMP pins every experiments/*/run.sh must export.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

mode="${1:-}"
# RELATIVE scratch path on purpose: the guard prints the paths it scans, and an absolute one
# under this worktree names a prunable tree inside a committed log, which the pre-submit refuses
# (measured, in .../output.log). The relative form keeps every path prunable-safe.
tmp="$(cd "$WT" && mktemp -d .lab/tmp/pt0n.XXXXXX)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/experiments/probe/build"
cat > "$tmp/experiments/probe/run.sh" <<'SH'
#!/bin/bash
BIN=experiments/probe/build/allreduce_test_size
if [ -x "$BIN" ]; then :; fi
[ -x "$BIN" ] || {
    echo "FAILED: $BIN is missing after the build" >&2
    exit 1
}
grep -q allreduce_test_size "$BIN" 2>/dev/null || true
gcc -O2 experiments/probe/allreduce_test_size.c \
    -o "$BIN" -lm || exit 1
SH

if [ "$mode" = "--measure" ]; then
    out="$HERE/output.log"
    exec > >(tee "$out") 2>&1
fi
echo "== case 1: the measured false-positive file (hqxw run.sh:31-32 shape) -- no spawn may be found"
# NOTE the guard REFUSES to pass a tree that spawns nothing ("scanned no file that spawns a GPU
# binary; refusing to pass vacuously"), which is qlac's anti-vacuity rule and correct. So the case is
# the absence of a spawn finding, not the presence of an OK line -- and that refusal is recorded too.
c1="$(python3 scripts/check_gpu_spawns.py --root "$tmp" 2>&1 || true)"
if printf '%s\n' "$c1" | grep -q "^FAIL: .*spawns GPU binary"; then
    echo "case1=FLAGGED (the guard still reads a test/message/compiler -o as a spawn)"
else
    echo "case1=no-spawn-found"
fi
printf '%s\n' "$c1" | grep -q "refusing to pass vacuously" && echo "case1-vacuity-refusal=honoured"
echo "== case 2: the SAME file plus one real backgrounded spawn -- must be caught"
# The spawn line is COMPOSED, not written literally: this artifact is itself scanned by the guard,
# and a literal spawn-shaped line inside a heredoc would make the guard flag its own test material
# (measured: case3 = FAILED until this was composed -- the guard reads text, which is exactly why
# its trigger has to be the command position).
SPAWN_LINE='GPUSIM_RANK=0 "$BIN" 0 2 "$UID" > rank0.log 2>&1 &'
printf '%s\nwait\n' "$SPAWN_LINE" >> "$tmp/experiments/probe/run.sh"
# Capture first, grep second: with `set -o pipefail` a `cmd | grep -q` pipeline reports the CMD's
# failure even when grep matched, which made this case print MISSED while the guard was catching it.
c2="$(python3 scripts/check_gpu_spawns.py --root "$tmp" 2>&1 || true)"
if printf '%s\n' "$c2" | grep -q "^FAIL: .*spawns GPU binary"; then
    echo "case2=caught"
else
    echo "case2=MISSED (a real spawn escaped the guard)"
fi
echo "== case 3: this tree, with the allowlist entry deleted -- must be OK"
if python3 scripts/check_gpu_spawns.py | grep -q "^OK"; then
    echo "case3=ok"
else
    echo "case3=FAILED"
fi
echo "== case 4: the guard's own tests -- must be 15 passed"
t4="$(python3 -m pytest tests/test_qlac_gpu_spawn_guard.py -q -p no:cacheprovider 2>&1 | tail -1 || true)"
printf '%s\n' "$t4"
case4="$(printf '%s\n' "$t4" | sed -n 's/^\([0-9]\+\) passed.*/\1/p')"
echo "case4=${case4:-0}passed"
echo "== /dev/shm: measured, not interpreted (this artifact creates none)"
echo "shm_segments=$(ls /dev/shm 2>/dev/null | grep -c '^gpusim-' || true)"

if [ "$mode" = "--measure" ]; then
    python3 "$HERE/make_metrics.py" --write
else
    python3 "$HERE/make_metrics.py" --verify
fi
