#!/usr/bin/env python3
"""A disposable tree's lifetime must be a SUPERSET of the jobs its stage submits.

gpu-sim-s11n part (c).  Measured on 2026-12-01: five jobs submitted by the append-only
walk exited 127 with "gpqueue: working directory no longer exists" because the walk's
scratch tree was removed while the jobs it had submitted were still queued
(20261201t130848-9978e9a3, t132025-8a5eb82e, t132527-3ecb1b40, t134034-bf8f097c,
t134536-8f4781de).  A submission's cwd is a BORROWED resource: the submitting side owns
the tree, so the submitting side must SETTLE its queue entries before the tree goes
away -- let them finish within a bound, or cancel them, and in both cases prove from
the job record that they are terminal before removing anything.

Why the registry lives outside the tree: the job's own record of itself lives inside
the tree (`--job-file experiments/<...>/.lab/tmp/...`), so a tree removed at the wrong
moment takes its own evidence with it.  gpu_run.sh appends every job id to the path in
GPU_RUN_JOB_REGISTRY, which the caller sets to a path it owns until the walk is done.

What this module refuses to do: report an id it cannot classify as terminal.  A
missing record is classified ABSENT and named (gpqueue keeps a record until a
TERMINAL job is cleared, so an id with no record is not running anything), but a job
still queued/running at the end is an unsettled id with its state printed -- never a
silent removal, and never "a failure the retry cannot explain".
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# gpqueue's TERMINAL_STATES (gpqueue.py): the states a wait can end in.
TERMINAL_STATES = frozenset({
    "finished", "failed", "canceled", "timed_out", "killed_oom", "killed_underused",
})
JOB_ID_RE = re.compile(r"^\d{8}t\d{6}-[0-9a-f]{8}$")
# The queue client.  A module constant (not an env knob) so a test can point it at a
# fake without inventing a production setting:
TS_BIN = "ts"


def default_jobs_dir() -> Path:
    return Path.home() / ".local" / "state" / "gpqueue" / "jobs"


def read_job_file(path) -> list[str]:
    """Job ids from a registry/job-file: one per line, blanks and '#' ignored, order kept.

    An unreadable-but-absent file is an EMPTY registry (no submission was made), which is
    legitimate: the CPU-only phases of the walk submit nothing.  Duplicates are collapsed
    because a retrying row appends the same pair of ids to the same file.
    """
    p = Path(path)
    if not p.is_file():
        return []
    ids: list[str] = []
    for line in p.read_text(errors="replace").splitlines():
        line = line.split("#", 1)[0].strip()
        if line and line not in ids:
            ids.append(line)
    return ids


def record_path(job_id: str, jobs_dir=None) -> Path:
    return Path(jobs_dir or default_jobs_dir()) / f"{job_id}.json"


def read_record(job_id: str, jobs_dir=None):
    try:
        return json.loads(record_path(job_id, jobs_dir).read_text())
    except (OSError, ValueError):
        return None


def _iso(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _seconds(later, earlier):
    if later is None or earlier is None:
        return None
    return int(round((later - earlier).total_seconds()))


def job_view(job_id: str, jobs_dir=None) -> dict:
    """The job as a verdict: is it terminal, and what did its record measure?

    `state` is the record's own state, or one of two names that mean "not running
    anything": ABSENT (no record) and INVALID-ID (not a gpqueue id).  Both are named,
    and `terminal` is False for a state this module does not recognise -- an unknown
    state is not permission to remove the tree.
    """
    if not JOB_ID_RE.match(job_id or ""):
        return {"id": job_id, "state": "invalid-id", "terminal": False,
                "record": None, "queued_s": None, "run_s": None, "cwd": None}
    rec = read_record(job_id, jobs_dir)
    if rec is None:
        if record_path(job_id, jobs_dir).exists():
            # A record that exists and cannot be parsed is NOT permission to remove
            # the tree: it is an id whose state nobody can read.
            return {"id": job_id, "state": "unreadable", "terminal": False,
                    "record": str(record_path(job_id, jobs_dir)), "queued_s": None,
                    "run_s": None, "cwd": None}
        return {"id": job_id, "state": "absent", "terminal": True,
                "record": None, "queued_s": None, "run_s": None, "cwd": None,
                "why": "no record: gpqueue keeps a record until a TERMINAL job is "
                       "cleared, so an id with no record is not running"}
    state = str(rec.get("state") or "unknown")
    created = _iso(rec.get("created_at"))
    started = _iso(rec.get("started_at"))
    finished = _iso(rec.get("finished_at"))
    return {
        "id": job_id,
        "state": state,
        "terminal": state in TERMINAL_STATES,
        "record": str(record_path(job_id, jobs_dir)),
        "queued_s": _seconds(started, created),
        "run_s": _seconds(finished, started),
        "cwd": rec.get("cwd"),
    }


def cancel_ids(ids, jobs_dir=None):
    """Ask the queue to cancel each id.  Returns (cancelled_ids, errors{id: text}).

    `ts -k` is the only cancellation path (gpqueue refuses anything else); it is a
    request, so the caller must still prove terminality by re-reading the record.
    """
    cancelled, errors = [], {}
    for job_id in ids:
        if not JOB_ID_RE.match(job_id or ""):
            errors[job_id] = "not a gpqueue job id; nothing to cancel"
            continue
        try:
            r = subprocess.run([TS_BIN, "-k", job_id], capture_output=True, text=True,
                               timeout=120)
        except (OSError, subprocess.SubprocessError) as exc:
            errors[job_id] = f"could not run `{TS_BIN} -k`: {exc}"
            continue
        out = ((r.stdout or "") + (r.stderr or "")).strip()
        if r.returncode == 0:
            cancelled.append(job_id)
        else:
            errors[job_id] = f"`{TS_BIN} -k {job_id}` exit {r.returncode}: {out[-300:]}"
    return cancelled, errors


def settle(ids, jobs_dir=None, bound_s: float = 60.0, grace_s: float = 60.0,
           cancel=None, clock=time.monotonic, sleep=time.sleep,
           poll_s: float = 1.0):
    """Wait `bound_s` for every id to end, cancel what has not, then prove it ended.

    Returns a report; `report["settled"]` is True only when every id is terminal or
    provably absent.  An id that is still queued/running after the cancellation grace
    is listed in `unsettled` WITH ITS STATE, and the caller must not remove the tree.
    """
    cancel = cancel or cancel_ids
    ids = list(ids)
    t0 = clock()

    def views():
        return {job_id: job_view(job_id, jobs_dir) for job_id in ids}

    def wait_until(deadline):
        while True:
            current = views()
            if all(v["terminal"] for v in current.values()):
                return current
            remaining = deadline - clock()
            if remaining <= 0:
                return current
            sleep(min(poll_s, remaining))

    current = wait_until(t0 + float(bound_s))
    cancel_requested, cancel_errors = [], {}
    if not all(v["terminal"] for v in current.values()):
        # The tree is about to go away; anything still queued or running can never be
        # allowed to start/continue against it.
        pending = [i for i, v in current.items() if not v["terminal"]]
        cancel_requested, cancel_errors = cancel(pending)
        current = wait_until(clock() + float(grace_s))

    final = [current[i] for i in ids]
    unsettled = [{"id": v["id"], "state": v["state"], "record": v.get("record")}
                 for v in final if not v["terminal"]]
    waits = [v["queued_s"] for v in final if v["queued_s"] is not None]
    runs = [v["run_s"] for v in final if v["run_s"] is not None]
    return {
        "ids": ids,
        "settled": not unsettled,
        "unsettled": unsettled,
        "terminal": {v["id"]: v["state"] for v in final if v["terminal"]},
        "absent": [v["id"] for v in final if v["state"] == "absent"],
        "cancel_requested": cancel_requested,
        "cancel_errors": cancel_errors,
        "queue_wait_s": sum(waits) if waits else None,
        "run_s": sum(runs) if runs else None,
        "waited_s": int(round(clock() - t0)),
        "bound_s": bound_s,
        "jobs": [{k: v.get(k) for k in ("id", "state", "queued_s", "run_s", "cwd")}
                 for v in final],
    }


def summarize(report: dict) -> str:
    """One line: what the queue cost, and what (if anything) did not end."""
    parts = []
    n = len(report.get("ids") or [])
    parts.append(f"{n} job(s)")
    terminal = report.get("terminal") or {}
    if terminal:
        parts.append("end states " + ", ".join(
            f"{k}={terminal[k]}" for k in sorted(terminal)))
    if report.get("cancel_requested"):
        parts.append("cancelled at the bound: " + ", ".join(report["cancel_requested"]))
    if report.get("queue_wait_s") is not None:
        parts.append(f"queue wait {report['queue_wait_s']}s")
    if report.get("run_s") is not None:
        parts.append(f"run {report['run_s']}s")
    if report.get("unsettled"):
        parts.append("UNSETTLED: " + ", ".join(
            f"{u['id']}={u['state']}" for u in report["unsettled"]))
    for job_id, err in (report.get("cancel_errors") or {}).items():
        parts.append(f"cancel error {job_id}: {err}")
    return "; ".join(parts)


def teardown(tree, registry, git_root=None, jobs_dir=None, bound_s: float = 60.0,
             grace_s: float = 60.0, cancel=None, sleep=time.sleep):
    """Settle the registry, and only then remove the tree.

    The removal is the second half of one invariant: the tree's lifetime is a superset
    of its jobs' lifetimes.  When an id cannot be settled the tree is KEPT and the
    report says which id and which state, so the next reader does not have to infer
    it from an exit-127 job hours later.
    """
    tree = Path(tree)
    ids = read_job_file(registry)
    report = settle(ids, jobs_dir=jobs_dir, bound_s=bound_s, grace_s=grace_s,
                    cancel=cancel, sleep=sleep)
    report["tree"] = str(tree)
    report["removed"] = False
    report["refused"] = not report["settled"]
    if report["refused"]:
        return report
    if git_root:
        # Named target: -C <root> names the repository whose worktree list this is
        # (AGENTS.md "destructive git: name the target").
        subprocess.run(["git", "-C", str(git_root), "worktree", "remove", "--force",
                        str(tree)], capture_output=True, text=True)
    if tree.exists():
        shutil.rmtree(tree, ignore_errors=True)
    if git_root:
        subprocess.run(["git", "-C", str(git_root), "worktree", "prune"],
                       capture_output=True, text=True)
    report["removed"] = not tree.exists()
    return report


def _print_report(report: dict, as_json: bool):
    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print("job_lifecycle: " + summarize(report))
        if report.get("refused"):
            print("job_lifecycle: REFUSING to remove %s -- a job it submitted is not "
                  "terminal" % report.get("tree"), file=sys.stderr)
        elif "removed" in report:
            print("job_lifecycle: removed %s (jobs terminal: %s)"
                  % (report.get("tree"), report.get("settled")))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--registry", required=True,
                       help="file of job ids (one per line) submitted from the tree")
        p.add_argument("--jobs-dir", default=None,
                       help="gpqueue job-record dir (default $HOME/.local/state/gpqueue/jobs)")
        p.add_argument("--bound", type=float, default=60.0,
                       help="seconds to let submitted jobs finish before cancelling")
        p.add_argument("--grace", type=float, default=60.0,
                       help="seconds to let a cancellation take effect")
        p.add_argument("--json", action="store_true")

    s = sub.add_parser("settle", help="settle a registry; no removal")
    common(s)
    t = sub.add_parser("teardown", help="settle the registry, then remove the tree")
    common(t)
    t.add_argument("--tree", required=True)
    t.add_argument("--git-root", default=None,
                   help="repository whose worktree list owns --tree (optional)")
    args = ap.parse_args(argv)

    if args.cmd == "settle":
        report = settle(read_job_file(args.registry), jobs_dir=args.jobs_dir,
                        bound_s=args.bound, grace_s=args.grace)
    else:
        report = teardown(args.tree, args.registry, git_root=args.git_root,
                          jobs_dir=args.jobs_dir, bound_s=args.bound,
                          grace_s=args.grace)
    _print_report(report, args.json)
    return 0 if report["settled"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
