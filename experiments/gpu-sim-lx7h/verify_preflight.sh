#!/usr/bin/env bash
# gpu-sim-lx7h: gpu_run.sh's preflight reads the quantity that actually fails.
#
#   1. the script still parses;
#   2. the preflight's own cases (the extracted function, stubbed df, simulated
#      metadata readings through the REAL checker);
#   3. a real non-btrfs target: the checker says "not btrfs" and the preflight
#      passes -- the check must not false-fail off btrfs.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
cd "$ROOT"
fail() { echo "LX7H FAIL: $*" >&2; exit 1; }

# gpu-sim-89mu: the daemon/caller TMPDIR may be INSIDE a work tree (conftest
# refuses that), so use the scratch base gate_tmpdir.py proves outside every
# work tree and remove it on exit -- the replay must work under the gate's env.
SCRATCH="$(python3 scripts/gate_tmpdir.py)" || fail "no TMPDIR outside every work tree"
export TMPDIR="$SCRATCH" TEMP="$SCRATCH" TMP="$SCRATCH"
trap 'rm -rf "$SCRATCH"' EXIT

bash -n scripts/gpu_run.sh || fail "scripts/gpu_run.sh does not parse"
echo "bash -n: ok"

python3 -m pytest -q tests/test_lx7h_gpu_preflight.py 2>&1 | tail -1 \
    | sed 's/ in [0-9.]*s$//' | sed 's/^/preflight cases: /'

tmp=$(mktemp -d "${TMPDIR:-${PWD}/.lab/tmp/lx7h}/nonbtrfs.XXXXXX")
python3 scripts/check_fs_headroom.py --path /dev/shm > "$tmp/out" 2>&1 && rc=0 || rc=$?
echo "non-btrfs target: rc=$rc $(head -1 "$tmp/out")"
[ "$rc" = 0 ] || fail "the checker refuses a non-btrfs path: the preflight would false-fail off btrfs"
rm -rf "$tmp"
