#!/usr/bin/env bash
# Reproduce this artifact's record from committed bytes. No device, no clock, no network: the only measured
# input is the rows file a gpqueue job produced (cited in job.json).
#
#   run.sh --measure   regenerate metrics.json and output.log in place (the declared measuring mode)
#   run.sh --verify    re-derive in memory and compare with the committed bytes (default)
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
# scratch OUTSIDE every work tree (gpu-sim-89mu): a temp dir inside the repo is refused by conftest --
# `git -C <subdir>` resolves to the repo that contains it, so a fixture that builds a "clean copy" under it
# can read and MOVE the real refs. The gate already exports such a dir, so it is KEPT when present; the
# guard's own resolver supplies one when this runs standalone. /tmp itself is the quota-limited tmpfs
# u6j5 warns about, so it is never the fallback.
export TMPDIR="${TMPDIR:-$(python3 "$ROOT/scripts/gate_tmpdir.py")}"
export CUDA_VISIBLE_DEVICES=""
case "${1:---verify}" in
  --measure) python3 "$HERE/gen_metrics.py" --write ;;
  --verify)  python3 "$HERE/gen_metrics.py" --check ;;
  *) echo "usage: run.sh [--measure|--verify]" >&2; exit 2 ;;
esac
