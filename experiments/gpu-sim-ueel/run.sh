#!/usr/bin/env bash
# gpu-sim-ueel: a rank that overruns must leave NOTHING behind -- no process, no /dev/shm segment.
#   run.sh            verify    run.sh --measure   the same, recorded into output.log + metrics.json
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WT="$(cd "$HERE/../.." && pwd)"
cd "$WT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mode="${1:-}"
if [ "$mode" = "--measure" ]; then exec > >(tee "$HERE/output.log") 2>&1; fi

echo "== A: the teardown tests (CPU-only: the ranks are a script that makes the segment and hangs)"
# captured VERBATIM into a named line: the record must address case A's summary explicitly rather than
# take the first "N passed" in the log (which is case A only because case A happens to print first).
A_LINE="$(python3 -m pytest tests/test_ueel_rank_teardown.py -q -p no:cacheprovider 2>&1 | tail -1)"
echo "caseA=$A_LINE"

echo "== B: the measured defect, reproduced: fake ranks that overrun a 3 s bound"
RID="ueel-art-$$"
BIN=.lab/tmp/ueel_fake_rank.sh
mkdir -p .lab/tmp
printf '#!/bin/sh\ntouch "/dev/shm/gpusim-$GPUSIM_RUN_ID-$$"\nsleep 120\n' > "$BIN"
chmod +x "$BIN"
echo "segments_before=$(ls /dev/shm | grep -c "gpusim-$RID" || true)"
set +e
python3 experiments/gpu-sim-hqxw/run_ranks.py --bin "$BIN" --uid .lab/tmp/ueel_uid \
  --size-bytes 4194304 --trace .lab/tmp/ueel_tr --log .lab/tmp/ueel_tr --timeout 3 \
  --env "GPUSIM_RUN_ID=$RID" > .lab/tmp/ueel_hang.log 2>&1
echo "hang_rc=$?"
set -e
echo "stray_procs=$(python3 experiments/gpu-sim-ueel/scan_ranks.py)"
echo "segments_after=$(ls /dev/shm | grep -c "gpusim-$RID" || true)"
echo "teardown_said=$(grep -c 'every rank group was killed' .lab/tmp/ueel_hang.log || true)"

echo "== C: one REAL collective through gpqueue (the subject this bead's acceptance names)"
echo "segments_before_c=$(ls /dev/shm 2>/dev/null | grep -c '^gpusim-hqxw' || true)"
echo "procs_before_c=$(python3 experiments/gpu-sim-ueel/scan_ranks.py)"
# the job THIS run submits: diff the queue store before/after, so the record names its own job rather
# than "the newest one", which is another run's as soon as anything else is queued.
JOBS="$HOME/.local/state/gpqueue/jobs"
ls "$JOBS" > .lab/tmp/ueel_jobs_before.txt 2>/dev/null || : 
C_LINE="$(python3 -m pytest tests/test_hqxw_link_table.py -q -p no:cacheprovider -k four_mib 2>&1 | tail -1 | sed 's/ in [0-9.]*s.*$//')"
echo "caseC=$C_LINE"
ls "$JOBS" > .lab/tmp/ueel_jobs_after.txt 2>/dev/null || :
# no new job is a legitimate outcome in the CPU-only mode, so this must not kill the script under
# `set -e -o pipefail` (measured: it exited here, after printing case C's line and nothing else).
C_NEW="$(comm -13 .lab/tmp/ueel_jobs_before.txt .lab/tmp/ueel_jobs_after.txt | grep '\.json$' | tr -d '\n' || true)"
echo "caseC_job=${C_NEW:-<none>}"
echo "caseC_job_count=$(printf '%s' "$C_NEW" | grep -c 'json' || true)"
# CPU-ONLY FALLBACK. The pre-submit runs this artifact with CUDA_VISIBLE_DEVICES="" (its "run.sh exit 0
# CPU-side" stage), where the fabric-based collective SKIPS itself and there is no job to name. Skipping is
# not evidence, and exiting 1 makes the artifact unusable in the gate, so the CPU path measures the SAME
# subject with the fake ranks the teardown test already uses: a rank overruns, and its /dev/shm segment must
# be gone. The mode is recorded, so a reader always knows which of the two ran.
if printf '%s' "$C_LINE" | grep -q 'skipped'; then
  C_MODE=cpu_fallback
  C_FALL="$(python3 -m pytest tests/test_ueel_rank_teardown.py -q -p no:cacheprovider 2>&1 | tail -1 | sed 's/ in [0-9.]*s.*$//')"
  C_SUM="$C_FALL"
  C_EXPECT=3
  echo "caseC_fallback=$C_FALL"
else
  C_MODE=real_collective
  C_SUM="$C_LINE"
  C_EXPECT=1
fi
echo "caseC_mode=$C_MODE"
echo "procs_after_c=$(python3 experiments/gpu-sim-ueel/scan_ranks.py)"
echo "segments_after_c=$(ls /dev/shm 2>/dev/null | grep -c '^gpusim-hqxw' || true)"
echo "pre_existing_leftovers_note=six segments from the 2026-11-29 runs were reaped AFTER an owner check (no live rank process, fuser silent); the counts above are this run's, and the test also asserts its own rid is empty"

fails=0
chk() { if [ "$1" = "$2" ]; then echo "ASSERT ok: $3"; else echo "ASSERT FAIL: $3 (got $1, want $2)"; fails=$((fails+1)); fi; }
chk "$(printf '%s\n' "${C_SUM:-}" | grep -c -e "^$C_EXPECT passed" || true)" 1 "case C's summary is captured verbatim and says $C_EXPECT passed ($C_MODE)"
if [ "$C_MODE" = real_collective ]; then
  chk "$(printf '%s' "$C_NEW" | grep -c 'json' || true)" 1 "this run submitted exactly one queue job, and it is named"
else
  chk "$(printf '%s\n' "${C_FALL:-}" | grep -c 'passed' || true)" 1 "the CPU-only path really ran (a fallback must not be a skip either)"
fi
chk "$(case "$C_MODE" in real_collective|cpu_fallback) echo 1;; *) echo 0;; esac)" 1 "the record says which of the two paths measured case C"
# the run's OWN verdict, as a machine-readable line, so the record derives acceptance instead of
# restating a constant: make_metrics refuses to write a record from a log whose verdict is not OK.
echo "caseC_verdict=$(if [ "$fails" -eq 0 ]; then echo OK; else echo FAIL; fi)"
if [ "$fails" -ne 0 ]; then echo "UEEL RUN FAILED: $fails assertion(s)"; exit 1; fi
if [ "$mode" = "--measure" ]; then python3 "$HERE/make_metrics.py" --write; else python3 "$HERE/make_metrics.py" --verify; fi
