#!/usr/bin/env bash
# gpu-sim-smhb: the GDR/dmabuf bridge, measured.
#
#   bash experiments/gpu-sim-smhb/run.sh              # transcript only (default)
#   bash experiments/gpu-sim-smhb/run.sh --measure    # + rewrite metrics.json
#
# The measuring mode is declared in measure.json and re-executed by
# scripts/check_metrics_staleness.py. The build+run recipe lives in arm.py, the
# same module tests/test_smhb_gdr_through_runtime.py uses: one copy, so the
# artifact cannot drift from the suite arm.
#
# THIS SCRIPT OWNS output.log: only the declared measuring mode (measure.json,
# `--measure`) installs the transcript, and it does so with an atomic rename, so
# measure.json's "outputs" list is true and the checker's move-aside-then-
# recreate test can pass while the DEFAULT mode writes no tracked file at all.
#
# CPU-ONLY: nothing here touches a device, so it never goes through gpqueue.
set -euo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"   # experiments/<id> -> repo root, cwd-independent
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# gfs7m + the land-blocker rule: output.log is TRACKED, so its bytes must be a
# function of the code, not of this run. The probe prints heap addresses (mr=0x...),
# which change every execution; they are normalized here, at the only place that
# writes the transcript, so a re-execution reproduces byte-identical output.
#
# WHY SCRATCH + RENAME (gpu-sim-smhb attempt 6): the pre-submit gate re-executes
# `bash run.sh` with NO ARGS while its suite runs. An in-place `tee` then has two
# failure modes, both of which dirty this tracked file and make every nested gate
# abort on 'worktree is dirty at start (output.log)': (a) the default transcript
# lacks the measure-only final line, so a completed non-measuring run rewrites
# HEAD minus one line; (b) a writer killed mid-write leaves the same truncated
# bytes. The default mode therefore writes NO tracked file; --measure builds the
# record in scratch and installs it with mv(1), so a kill at any point leaves the
# committed bytes untouched.
MEASURE=0
for a in "$@"; do if [ "$a" = "--measure" ]; then MEASURE=1; fi; done

mkdir -p "$ROOT/.lab/tmp"
TRANSCRIPT="$(mktemp "$ROOT/.lab/tmp/smhb-output.XXXXXX")"
chmod 0644 "$TRANSCRIPT"
trap 'rm -f "$TRANSCRIPT"' EXIT      # SIGKILL cannot be trapped: .lab/tmp is ignored

rc=0
python3 "$EXP/arm.py" "$@" 2>&1 \
  | sed -E 's/0x[0-9a-fA-F]+/0x<addr>/g' \
  > "$TRANSCRIPT" || rc=$?
cat "$TRANSCRIPT"
if [ "$rc" -ne 0 ]; then
  echo "run.sh: arm exited $rc; the committed record was NOT rewritten" >&2
  exit "$rc"
fi
if [ "$MEASURE" -eq 1 ]; then
  mv -f "$TRANSCRIPT" "$EXP/output.log"   # same filesystem: atomic rename
  trap - EXIT
fi
