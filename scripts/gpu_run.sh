#!/usr/bin/env bash
# gpu_run.sh -- the ONLY path for GPU work in this repo: SUBMIT IT TO gpqueue.
#
# HUMAN DIRECTIVE, 2026-11-30, after two leaked GPU hangs in one night:
#   1. everything that touches the GPU goes through the queue -- no direct spawns from
#      measure.py, run.sh, tests, worktrees or shells;
#   2. GPU work without a job id is unverifiable, so this wrapper records one;
#   3. parent death kills children: the timeout is the SECOND line of defence, not the first.
#
# Why a queue submission rather than a local `timeout`: a locally-run GPU command holds the
# shared device with nothing recording who holds it, for how long, or what it consumed. On
# 2026-11-30 two `allreduce_test_size` ranks ran for 2.5 minutes at 100% GPU and 942 MiB each
# after the Python parent that spawned them had gone; they were invisible to the queue and had
# to be killed by hand. `ts` writes ~/.local/state/gpqueue/jobs/<id>.json with the command, cwd,
# exit code, wall time and GPU utilisation, and it kills the job at --max-runtime.
#
# USAGE
#   scripts/gpu_run.sh <timeout> [--log FILE] [--job-file FILE] [-L LABEL] -- <command> [args...]
#
#   timeout      REQUIRED, e.g. 60s / 5m. There is no default: a default is a forgotten bound.
#                It becomes the job's --max-runtime.
#   --log FILE   Optional; the job's queue log is copied there after the wait.
#   --job-file   Optional; the job id is appended to this file (one id per line) so an artifact
#                can cite the queue record it came from.
#   --job-record Optional; after the wait, the job's STORE RECORD is embedded here as JSON
#                ({"job_id", "job_record", "job_record_sha256"}). PROVENANCE TRAVELS WITH THE
#                ARTIFACT (gpu-sim-0bxq): the store has a retention policy and prunes, so a
#                permanent record that only cites an id becomes unverifiable with age. Put this
#                object in job.json's jobs[] entry and the spawn guard verifies it from the
#                artifact alone -- an empty store changes nothing.
#   GPU_RUN_JOB_REGISTRY (env, optional): file the job id is ALSO appended to. Set it
#                to a path OUTSIDE a disposable tree that owns this submission's cwd, so
#                a teardown can settle/cancel the job before removing the tree
#                (scripts/job_lifecycle.py, gpu-sim-s11n part c).
#   -L LABEL     Job description; defaults to the command's basename.
#
# EXIT STATUS: the job's exit code, 124 if the queue killed it for running past --max-runtime,
# or 2 on usage/submission error.  A submission that does not produce a job id FAILS CLOSED --
# this script never falls back to running the command directly.
#
# REMINDER: >10m of wall time needs a trial pair (ts --trial ...); short smokes pass
# --max-runtime 10m or less.

set -uo pipefail

usage() {
    echo "usage: $0 <timeout> [--log FILE] [--job-file FILE] [--job-record FILE] [-L LABEL] -- <command> [args...]" >&2
    exit 2
}

# Headroom preflight (gpu-sim-u6j5 + gpu-sim-lx7h): refuse if the log/target dir
# has < 1 GiB of DATA free, or if the filesystem's btrfs METADATA is in the band
# where rename() dies.
#
# WHY BOTH QUANTITIES (gpu-sim-lx7h, measured 2026-12-07T05:10Z on this box):
# df's `$4` is the DATA profile and cannot see a full metadata block group. At the
# moment the filesystem's writes were BLOCKING, df read 149 GiB available
# (156,324,536 KiB) while metadata was 96.80% used (519-525 MiB free) and 16-17
# processes sat in D state, the lab daemon blocked 4.2h. A run started under that
# reading does not fail fast -- it hangs on its own log write, which reads like a
# hung job rather than a refused one.
#
# THE METADATA FLOOR IS MEASURED, NOT GUESSED HERE. scripts/check_fs_headroom.py
# owns the metadata math and the floor: 0.512 GiB free metadata was the measured
# rename() failure point and the lab suite's peak is 0.542 GiB, so free minus
# peak must stay above the failure point (>= 1.054 GiB; the checker uses 1.05
# GiB -- gpu-sim-cywp2/36ug). That checker is already a hard gate stage, so the
# GPU lane and the gate agree on the same measured number instead of defining a
# second one.
#
# BOTH numbers are printed on every refusal, because the remedies differ: data
# means "use a project-local dir, not /tmp"; metadata means the btrfs metadata
# profile cannot absorb this run's writes.  On a metadata refusal the preflight
# prints the checker's full output, including its remedy list: steps 1-4 are
# user-space reclamation and only the final sudo balance step requires root
# (gpu-sim-ebmg).  An unreadable btrfs metadata profile is refused (fail closed)
# instead of being mapped to OK; non-btrfs remains metadata N/A -> OK.
gpu_run_preflight() {
    local dir="${1:-.}"
    local avail_kb headroom hout hline hrc data_ok=1 meta_ok=1
    local meta_kind=ok first_detail detail_line
    avail_kb=$(df -kP "$dir" 2>/dev/null | awk 'NR==2{print $4}')
    # Fail closed on an unreadable/unknown df reading too: "could not measure"
    # is not evidence of 1 GiB of free data.
    if [[ ! "${avail_kb:-}" =~ ^[0-9]+$ ]] || [ "$avail_kb" -lt 1048576 ]; then
        data_ok=0
    fi
    # Resolve the checker from THIS script's directory (the o4ke lesson: a
    # preflight that cannot be RUN is not a full filesystem, so that case is
    # named separately below).
    headroom="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/check_fs_headroom.py"
    hout=$(python3 "$headroom" --path "$dir" --require-readable-metadata 2>&1)
    hrc=$?
    hline=$(printf '%s\n' "$hout" | head -n 1)
    [ -n "$hline" ] || hline="(no output from check_fs_headroom.py)"
    if [ "$hrc" -eq 1 ]; then
        meta_ok=0
        meta_kind=headroom
    elif [ "$hrc" -eq 3 ]; then
        meta_ok=0
        meta_kind=unreadable
    elif [ "$hrc" -ne 0 ]; then
        echo "gpu_run: refusing to start: the btrfs metadata preflight could not run ($headroom exited $hrc from $(pwd)); a preflight that cannot run is not headroom." >&2
        echo "  data profile    : avail=${avail_kb:-unknown} KiB (floor 1048576 KiB) -> $([ "$data_ok" -eq 1 ] && echo ok || echo TRIPPED)" >&2
        echo "  metadata profile: unavailable (check_fs_headroom.py exited $hrc)" >&2
        exit 2
    fi
    if [ "$data_ok" -eq 0 ] || [ "$meta_ok" -eq 0 ]; then
        echo "gpu_run: refusing to start: no headroom in $dir." >&2
        echo "  data profile    : avail=${avail_kb:-unknown} KiB (floor 1048576 KiB) -> $([ "$data_ok" -eq 1 ] && echo ok || echo TRIPPED)" >&2
        echo "  metadata profile: $hline" >&2
        if [ "$data_ok" -eq 0 ]; then
            echo "gpu_run: the DATA profile tripped: free space in $dir is below 1 GiB (or df could not report an available KiB count). Use a project-local dir, not /tmp." >&2
        fi
        if [ "$meta_ok" -eq 0 ]; then
            if [ "$meta_kind" = "unreadable" ]; then
                echo "gpu_run: the METADATA profile tripped: btrfs metadata usage at $dir is unreadable (gpu-sim-ebmg), so unreadable metadata is not evidence of headroom; this preflight fails closed. This is a measurement failure, not a data-space shortage; see the metadata detail above." >&2
            else
                echo "gpu_run: the METADATA profile tripped: the btrfs metadata block group cannot absorb this run's writes (df's data number is not authoritative on btrfs, gpu-sim-cywp/gpu-sim-lx7h). The checker's remedy is printed below: steps 1-4 are user-space reclamation; only step 5 (sudo btrfs balance) requires root, not more data-space cleanup." >&2
            fi
            first_detail=1
            while IFS= read -r detail_line; do
                if [ "$first_detail" -eq 1 ]; then
                    first_detail=0
                    continue
                fi
                echo "  metadata detail : $detail_line" >&2
            done <<< "$hout"
        fi
        exit 2
    fi
    echo "gpu_run: preflight OK: data avail=${avail_kb} KiB; metadata profile: $hline" >&2
}

# /dev/shm preflight (gpu-sim-e5w2): refuse if tmpfs is exhausted.
#
# The preflight is resolved from THIS script's directory, not the caller's cwd
# (gpu-sim-o4ke).  Measured 2026-12-11 while gpu-sim-ntf6's declared measuring
# mode ran `bash ../../scripts/gpu_run.sh ...` from its artifact directory: the
# old relative path did not exist there, python exited 2, the single `rc != 0`
# branch fired, and the refusal said "/dev/shm exhausted" on a tmpfs at 0%
# (df: 656K/15G).  A preflight that cannot be RUN is not a full tmpfs, so the
# two cases are now named separately and the message carries the preflight's
# path and the caller's cwd.
gpu_shm_preflight() {
    local preflight
    preflight="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/shm_preflight.py"
    python3 "$preflight" --dir /dev/shm --threshold "${SHM_THRESHOLD_PCT:-80}" >/dev/null 2>&1
    local rc=$?
    if [ "$rc" -eq 1 ]; then
        echo "gpu_run: refusing to start: /dev/shm exhausted (shm_preflight exited 1, see $preflight)." >&2
        exit 2
    elif [ "$rc" -ne 0 ]; then
        echo "gpu_run: refusing to start: the /dev/shm preflight could not run ($preflight exited $rc from $(pwd)); a preflight that cannot run is not a full /dev/shm." >&2
        exit 2
    fi
}

[ $# -ge 1 ] || usage
case "$1" in
    -h|--help) usage ;;
esac

TIMEOUT="$1"; shift
LOGFILE=""
JOBFILE=""
JOBRECFILE=""
LABEL=""
gpu_shm_preflight
gpu_run_preflight "."
while [ $# -gt 0 ]; do
    case "$1" in
        --log) LOGFILE="${2:-}"; shift 2 ;;
        --job-file) JOBFILE="${2:-}"; shift 2 ;;
        --job-record) JOBRECFILE="${2:-}"; shift 2 ;;
        -L|--description) LABEL="${2:-}"; shift 2 ;;
        --) shift; break ;;
        *) break ;;
    esac
done
[ $# -ge 1 ] || usage

case "$TIMEOUT" in
    ''|*[!0-9smh.]*) echo "gpu_run: error: timeout must look like 60s / 5m" >&2; exit 2 ;;
esac
[ -n "${LABEL:-}" ] || LABEL="$(basename "$1"): $(echo "$*" | cut -c1-80)"

# ATTRIBUTION: if the caller sets no GPQUEUE_AGENT_KEY every submission is attributed to
# lab-gpu-sim-implementer, NOT to whoever ran the wrapper (N3).  That is deliberate -- an
# artifact run from a worktree must have a stable agent -- but it means the queue record
# names the role, not the person, and should be read that way.
export GPQUEUE_AGENT_KEY="${GPQUEUE_AGENT_KEY:-lab-gpu-sim-implementer}"

# Submit.  `ts` prints the job id on stdout; anything else is a submission error and this
# script refuses rather than running the command locally behind the queue's back.
SUBMIT_OUT="$(ts --max-runtime "$TIMEOUT" -L "$LABEL" -- "$@" 2>&1)"
JOB="$(printf '%s\n' "$SUBMIT_OUT" | tail -1 | tr -d '[:space:]')"
if ! printf '%s' "$JOB" | grep -Eq '^[0-9]{8}t[0-9]{6}-[0-9a-f]{8}$'; then
    echo "gpu_run: SUBMISSION FAILED -- refusing to run a GPU command outside the queue." >&2
    printf '%s\n' "$SUBMIT_OUT" >&2
    exit 2
fi

echo "gpu_run: submitted $JOB (max-runtime $TIMEOUT): $LABEL"
[ -n "$JOBFILE" ] && printf '%s\n' "$JOB" >> "$JOBFILE"
# gpu-s11n (c): the CALLER may own the tree this submission's cwd lives in.  Record the
# id somewhere OUTSIDE that tree, so the tree's teardown can settle (or cancel) the job
# before removing the cwd -- the measured failure is exit 127 'gpqueue: working
# directory no longer exists'.
[ -n "${GPU_RUN_JOB_REGISTRY:-}" ] && printf '%s\n' "$JOB" >> "$GPU_RUN_JOB_REGISTRY"

# A wrapper that gave up on the wait must take its submission with it.  ID/max-runtime
# are the job's to enforce; cancellation is the waiter's.  SIGKILL (a Python
# subprocess timeout) cannot be trapped -- that is exactly why the registry exists.
cancel_on_signal() {
    _sig="$1"; _code="$2"
    trap - INT TERM HUP
    ts -k "$JOB" >/dev/null 2>&1 || true
    echo "gpu_run: caught SIG$_sig while waiting for $JOB -- cancellation requested" >&2
    exit "$_code"
}
trap 'cancel_on_signal INT 130' INT
trap 'cancel_on_signal TERM 143' TERM
trap 'cancel_on_signal HUP 129' HUP

ts -w "$JOB" >/dev/null 2>&1
trap - INT TERM HUP
REC="$HOME/.local/state/gpqueue/jobs/$JOB.json"
[ -f "$REC" ] || { echo "gpu_run: job $JOB finished but its record is missing: $REC" >&2; exit 2; }

read -r RC KILLED LOGPATH < <(python3 - "$REC" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(d.get("exit_code"), 1 if d.get("kill_reason") else 0, d.get("log") or "")
PY
)
# gpu-sim-0bxq: EMBED the record while it still exists. The store prunes (measured:
# 208 records, oldest 2026-12-05, so a 2026-11-30 citation can no longer be checked),
# and a permanent artifact must not depend on a volatile operational log. Written
# tmp+rename so a crashed run cannot leave a half record, and only when asked for.
if [ -n "$JOBRECFILE" ]; then
    python3 - "$REC" "$JOB" "$JOBRECFILE" <<'PY' || echo "gpu_run: warning: could not embed the record at $JOBRECFILE" >&2
import hashlib, json, os, sys
rec_path, job_id, out = sys.argv[1], sys.argv[2], sys.argv[3]
rec = json.load(open(rec_path))
canon = json.dumps(rec, sort_keys=True, separators=(",", ":"))
emb = {"job_id": job_id, "job_record": rec,
       "job_record_sha256": hashlib.sha256(canon.encode()).hexdigest()}
tmp = out + ".tmp"
with open(tmp, "w") as f:
    json.dump(emb, f, indent=2, sort_keys=True)
    f.write("\n")
os.replace(tmp, out)
PY
fi
LOG_ABS="${LOGPATH:-$HOME/.local/state/gpqueue/jobs/$JOB.log}"
if [ -n "$LOGFILE" ]; then
    cp -f "$LOG_ABS" "$LOGFILE" 2>/dev/null || echo "gpu_run: warning: could not copy $LOG_ABS to $LOGFILE" >&2
else
    cat "$LOG_ABS" 2>/dev/null || true
fi

if [ "$KILLED" = "1" ] && [ "$RC" = "124" ]; then
    echo "gpu_run.sh: TIMEOUT after $TIMEOUT -- the queue killed job $JOB (a hang, not a failure)" >&2
fi
echo "gpu_run: job $JOB exit $RC (record: $REC)"
exit "${RC:-2}"
