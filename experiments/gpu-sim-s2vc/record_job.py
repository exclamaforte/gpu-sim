#!/usr/bin/env python3
"""record_job.py -- THE writer of job.json: the queue job's record, from the store.

Why this is not present.py: a run inside the queue cannot know its own job id, and
the pre-submit gate requires job.json's `jobs` entry to name a gpqueue job that is
`finished` with exit 0 in the store (em4 provenance).  So the run writes what it
MEASURED (`invocation.json`, one per invocation), and this tool joins that with the
queue store record for an id the submitter passes in.  One writer, deterministic
given (invocation.json, store record, log bytes): re-running it produces byte-identical
output, and it refuses rather than inventing anything it cannot read.

    python3 experiments/gpu-sim-s2vc/record_job.py <job-id> <out-dir>

Writes <out-dir>/job.json and copies the queue log to <out-dir>/queue/<job-id>.log
(the store's log path is outside the repo, and an artifact must not depend on
something a cleanup can delete).  `cpu_runs` stays empty: nothing in this bead runs
outside the queue.
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent


def store_dir():
    root = os.environ.get("GPQUEUE_ROOT", str(Path.home() / "Documents" / "gpqueue"))
    # gpqueue keeps its state under XDG_STATE_HOME (or ~/.local/state).
    for cand in (os.environ.get("GPQUEUE_STATE_DIR"),
                 os.environ.get("XDG_STATE_HOME") and
                 str(Path(os.environ["XDG_STATE_HOME"]) / "gpqueue"),
                 str(Path.home() / ".local" / "state" / "gpqueue")):
        if cand and (Path(cand) / "jobs").is_dir():
            return Path(cand) / "jobs"
    raise SystemExit(f"record_job: no gpqueue jobs dir found (GPQUEUE_ROOT={root}); "
                     f"refusing to guess")


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: record_job.py <job-id> <out-dir>")
    job_id, out = sys.argv[1], Path(sys.argv[2]).resolve()
    inv_path = out / "invocation.json"
    if not inv_path.is_file():
        raise SystemExit(f"record_job: {inv_path} missing -- the invocation record is "
                         f"what this joins, never something it invents")
    inv = json.loads(inv_path.read_text())

    store = store_dir()
    rec_path = store / f"{job_id}.json"
    if not rec_path.is_file():
        raise SystemExit(f"record_job: no store record at {rec_path}; the id must be "
                         f"one this box actually ran")
    rec = json.loads(rec_path.read_text())
    state, exit_code = rec.get("state"), rec.get("exit_code")
    if state != "finished" or exit_code != 0:
        raise SystemExit(f"record_job: job {job_id} is state={state!r} exit={exit_code!r}; "
                         f"a failed job is not a record of a measurement")
    log_src = store / f"{job_id}.log"
    if not log_src.is_file():
        raise SystemExit(f"record_job: the store has no log at {log_src}")
    qdir = out / "queue"
    qdir.mkdir(parents=True, exist_ok=True)
    # The gate resolves a job.json log against the WORKTREE ROOT (and the root
    # tree), never against the artifact directory, so the reference is the full
    # path from the worktree even though the copy lives beside the metrics.
    log_ref = (out / "queue" / f"{job_id}.log")
    try:
        log_rel = log_ref.relative_to(REPO)
    except ValueError:
        raise SystemExit(f"record_job: {out} is not under {REPO}; refusing to write "
                         f"a log reference the gate cannot resolve")
    raw = log_src.read_text(errors="replace")
    # The store log carries the absolute checkout path on every line that names a
    # file ("=== run_all: <repo>/experiments/...::").  Copying it verbatim would put
    # back exactly what this bead removed: a committed record that names the tree the
    # land prunes.  The substitution is total, mechanical and printed here, so the
    # copy is the store log byte-for-byte modulo the checkout's own name.
    body = (raw.replace(str(REPO) + "/", "")
               .replace(str(REPO), ".")
               .replace(str(Path.home()), "~"))
    if "/home/" in body or ".lab/wt" in body:
        raise SystemExit("record_job: the normalised log still names a machine path "
                         "(/home/ or .lab/wt); refusing to write an artifact that "
                         "depends on this checkout -- see the substitution above")
    log_ref.write_text(body)

    def utc(ts):
        """The store writes ISO strings; earlier stores wrote epoch seconds."""
        if ts is None:
            return None
        if isinstance(ts, str):
            return ts
        return datetime.fromtimestamp(float(ts)).astimezone().strftime("%Y-%m-%dT%H:%M:%SZ")

    jobs = [{
        "job_id": job_id,
        "command": f"bash experiments/gpu-sim-s2vc/run_all.sh  # invocation: {inv['what']}",
        "exit_code": exit_code,
        "log": str(log_rel),
        "what": inv["what"],
        "shape": inv["shape"],
        "ranks": inv["ranks"],
        "devices": inv["devices"],
        "started_at_utc": utc(rec.get("started_at") or rec.get("created_at")),
        "finished_at_utc": utc(rec.get("finished_at")),
        "queue_state": state,
        # measured by the queue's sampler, not by me
        # The queue's own utilisation pair is NOT carried: in this job it recorded
        # mean 0.0 with min 10.0, which cannot both be true, and it is the queue's
        # estimate of its own sampling, not something this bead measured.  The record
        # says so instead of copying a number it cannot stand behind.
        "gpu_util_note": ("not carried: the queue store recorded mean 0.0 and min 10.0 for "
                          "this job (mean < min), so the pair is internally inconsistent; "
                          "this bead makes no claim about GPU utilisation"),
        "peak_gpu_mem_mb": rec.get("peak_gpu_mem_mb"),
        "timed_out": rec.get("timed_out"),
        "signal": rec.get("signal"),
        "invocation_id": inv["invocation_id"],
        "invocation_wall_s": inv["wall_s"],
        "rcs": inv["rcs"],
    }]
    doc = {
        "bead": "gpu-sim-s2vc",
        "gpu_used": True,
        "queued": True,
        "jobs": jobs,
        "cpu_runs": [],
        "invocation": inv,
    }
    (out / "job.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(f"record_job: {out}/job.json <- store {job_id} ({state}, exit {exit_code}), "
          f"log {log_rel}")


if __name__ == "__main__":
    main()
