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

# CPU-ONLY BY CONSTRUCTION (item (c), PI steer 2026-12-02). The verifying and measuring modes export the
# empty device list THEMSELVES, so the committed reproduce line is literally `bash run.sh --measure` and does
# not depend on the reader remembering an environment variable. An EMPTY CUDA_VISIBLE_DEVICES means "no
# devices" (that is how it silently vetoed three 8-rank runs once); the inverse mistake -- a mode advertised as
# CPU-side that drives the device -- is what three accidental queue jobs from following the old recipe were.
# The device half of this bead is a SEPARATE queue run, cited by id in job.json; nothing here submits one.
case "$mode" in
  ""|--measure|--verify)
    export CUDA_VISIBLE_DEVICES=""
    # the VALUE is its own parseable line (make_metrics reads it); the sentence is its own line, so the
    # record's field can be derived from the run rather than repeated as a literal.
    echo "cpu_only=1"
    echo "cpu_only_note=this mode exported CUDA_VISIBLE_DEVICES= itself (empty = no device visible), so this run cannot submit a queue job; the device evidence is the queue job job.json cites, run separately"
    ;;
esac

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
HANG_RC=$?
set -e
echo "hang_rc=$HANG_RC"
# HOST-WIDE observation, deliberately NOT part of the record: it counts every process anywhere on the host
# running the fake-rank script or the shared hqxw binary, so another tenant's run -- or a leftover from
# another run, which is the host state this bead exists to clean -- would change it. A committed number that
# moves because someone else ran something is not a record of this tree (PI ruling, 2026-12-02). Case B's own
# evidence is the rid-scoped segment count below and the teardown test's in-process assertion.
echo "host_note_rank_procs=$(python3 experiments/gpu-sim-ueel/scan_ranks.py)"
SEGS_AFTER="$(ls /dev/shm | grep -c "gpusim-$RID" || true)"
TEARDOWN_SAID="$(grep -c 'every rank group was killed' .lab/tmp/ueel_hang.log || true)"
echo "segments_after=$SEGS_AFTER"
echo "teardown_said=$TEARDOWN_SAID"

echo "== C: one REAL collective through gpqueue (the subject this bead's acceptance names)"
# THIS RUN's rid, handed to the test through the environment, so every case C count below is scoped to a
# name only this run can produce: a foreign gpusim-hqxw-* segment (another run's, or a leftover -- exactly
# the host state this bead exists to clean) can no longer enter the record. The test's own assertion that
# its rid is empty after the collective is the same fact from the inside.
# still UNIQUE per invocation (gpu-sim-hqxw 1b038a99: a reused rid would let a previous run's segment
# mask a leak): the pid alone can collide across worktrees, so a random suffix rides along.
C_RID="hqxw-4mib-ueel-$$-${RANDOM}"
export UEEL_CASE_C_RID="$C_RID"
echo "caseC_rid=$C_RID"
SEG_C_BEFORE="$(ls /dev/shm 2>/dev/null | grep -c "^gpusim-${C_RID}" || true)"
echo "segments_before_c=$SEG_C_BEFORE"
echo "host_note_shared_bin_procs_before=$(python3 experiments/gpu-sim-ueel/scan_ranks.py)"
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
if [ -n "$C_NEW" ]; then
  echo "caseC_job_note=this run submitted that job"
else
  echo "caseC_job_note=this run submitted NO job (CPU-only by construction); the SEPARATE device run job.json cites is not the source of any number in this file"
fi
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
echo "host_note_shared_bin_procs_after=$(python3 experiments/gpu-sim-ueel/scan_ranks.py)"
SEG_C_AFTER="$(ls /dev/shm 2>/dev/null | grep -c "^gpusim-${C_RID}" || true)"
echo "segments_after_c=$SEG_C_AFTER"
echo "counts_scope_note=every committed count is scoped to this run's own rid (case B gpusim-$RID, case C gpusim-$C_RID); host-wide observations are the host_note_* lines and live in this transcript only"

fails=0
chk() { if [ "$1" = "$2" ]; then echo "ASSERT ok: $3"; else echo "ASSERT FAIL: $3 (got $1, want $2)"; fails=$((fails+1)); fi; }
chk "$(printf '%s\n' "${C_SUM:-}" | grep -c -e "^$C_EXPECT passed" || true)" 1 "case C's summary is captured verbatim and says $C_EXPECT passed ($C_MODE)"
if [ "$C_MODE" = real_collective ]; then
  chk "$(printf '%s' "$C_NEW" | grep -c 'json' || true)" 1 "this run submitted exactly one queue job, and it is named"
else
  chk "$(printf '%s\n' "${C_FALL:-}" | grep -c 'passed' || true)" 1 "the CPU-only path really ran (a fallback must not be a skip either)"
fi
chk "$(case "$C_MODE" in real_collective|cpu_fallback) echo 1;; *) echo 0;; esac)" 1 "the record says which of the two paths measured case C"
# gpu-sim-ueel / PI RULE B (2026-12-02): a record that cannot fail is not a record. Case B's three numbers are
# the reproduction this bead exists for, so each is asserted here -- if the hang did not happen (rc != 2, e.g.
# the run was killed by something else or completed), or the overrun's segment survived, or the teardown did
# not report killing its group, then caseC_verdict is FAIL and make_metrics REFUSES to write a record.
chk "$HANG_RC" 2 "the overrun reproduced: run_ranks returned its OWN bound code (2), not a completion or a kill"
chk "$SEGS_AFTER" 0 "the overrun's own /dev/shm segment was reaped"
chk "$TEARDOWN_SAID" 1 "the teardown log says every rank group was killed"
chk "$SEG_C_AFTER" 0 "no segment of THIS RUN's rid survives case C"
# the run's OWN verdict, as a machine-readable line, so the record derives acceptance instead of
# restating a constant: make_metrics refuses to write a record from a log whose verdict is not OK.
echo "caseC_verdict=$(if [ "$fails" -eq 0 ]; then echo OK; else echo FAIL; fi)"
if [ "$fails" -ne 0 ]; then echo "UEEL RUN FAILED: $fails assertion(s)"; exit 1; fi
# THE TRANSCRIPT A READER CAN CHECK HERE (reviewer's REQUIRED item, PI ruling (3)): case C's own summary, the
# rid it used and the rid-scoped counts -- all produced by this script -- plus the job id next to the sentence
# that cites it, so it is clear which part is reproducible in this tree and which part is external evidence
# kept in the queue store. Written by every --measure run (a declared output), never pasted from the store.
if [ "$mode" = "--measure" ]; then
  {
    echo "# case C transcript -- written by experiments/gpu-sim-ueel/run.sh; RE-CREATED BY EVERY RUN, so the"
    echo "#   mode= line below says which run wrote THIS copy (the gate's is always the CPU fallback, because"
    echo "#   the device is hidden there). The device evidence is the job named in job.json, cited by id."
    echo "mode=$C_MODE"
    echo "rid=${C_RID:-<none: skipped>}"
    echo "caseC=${C_SUM:-<none>}"
    echo "caseC_job=${C_NEW:-<none>}"
    if [ -n "$C_NEW" ]; then
      echo "caseC_job_note=this run submitted that job, and every number above is that run's"
    else
      echo "caseC_job_note=this run submitted NO job (CPU-only by construction); the SEPARATE device run cited below is not the source of any number in this file"
    fi
    echo "segments_for_this_rid_before=${SEG_C_BEFORE:-0}"
    echo "segments_for_this_rid_after=${SEG_C_AFTER:-0}"
    # The CITED device evidence is job.json's, not this run's: the committed transcript must mean the same
    # thing whether it was produced on the device or (as the gate does) with the device hidden. This run's
    # own submission is named separately, so a reader can tell the two apart.
    CITED="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['jobs'][0]['job_id'])" \
             "$HERE/job.json" 2>/dev/null || echo "<none>")"
    echo "cited_job=$CITED"
    if [ "$CITED" != "<none>" ]; then
      echo "external: the device citation is queue job $CITED, cited by id. What its queue-store record holds"
      echo "          is the INNER ranks' line (run_ranks: ranks exited {1: 0, 0: 0}) and nothing else; it does"
      echo "          NOT hold an outer pytest summary, and none is claimed here -- the caseC= line above is"
      echo "          THIS run's own, printed by the committed test in this tree. Not re-pasted here."
    else
      echo "external: none cited in job.json"
    fi
    echo "reproduce: every number in this file and in metrics.json comes from this tree; bash run.sh --measure"
  } > "$HERE/case_c_evidence.txt"
fi
if [ "$mode" = "--measure" ]; then python3 "$HERE/make_metrics.py" --write; else python3 "$HERE/make_metrics.py" --verify; fi
