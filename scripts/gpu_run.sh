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

# Quota preflight (gpu-sim-u6j5): refuse if the log/target dir has < 1 GiB free.
gpu_run_preflight() {
    local dir="${1:-.}"
    local avail_kb
    avail_kb=$(df -kP "$dir" 2>/dev/null | awk 'NR==2{print $4}')
    if [[ -z "$avail_kb" || "$avail_kb" -lt 1048576 ]]; then
        echo "gpu_run: refusing to start: less than 1 GiB free in $dir (avail=${avail_kb:-unknown} KiB). Use a project-local dir, not /tmp." >&2
        exit 2
    fi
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
gpu_run_preflight "."
gpu_shm_preflight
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
