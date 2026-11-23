#!/usr/bin/env python3
"""Capture gpu-sim-8kjd's measurement from ONE invocation of run.sh.

Takes the run directory run.sh printed, copies that invocation's own log to
output.log, reads the summary run.sh wrote, and emits metrics.json + job.json.
Every number is read from the run; a missing or malformed value fails the
capture rather than being defaulted.  This is CPU-only work: job.json records
gpu_used false and why.
"""

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv):
    if len(argv) != 2:
        raise SystemExit("usage: capture.py <run dir printed by run.sh>")
    run_dir = Path(argv[1]).resolve()
    summary_path = run_dir / "summary.json"
    drift_log = run_dir / "drift.log"
    for p in (summary_path, drift_log):
        if not p.exists():
            raise SystemExit(f"missing {p}")
    summary = json.loads(summary_path.read_text())

    for key in ("rc", "wall_s", "drift_key_count", "facts_sha256_before",
                "facts_sha256_after", "artifact_unchanged",
                "tracked_file_dirty_lines"):
        if key not in summary:
            raise SystemExit(f"summary missing {key!r}")
    if summary["rc"] != 1:
        raise SystemExit(f"run did not report drift (rc={summary['rc']})")
    if summary["drift_key_count"] <= 0:
        raise SystemExit("run reported no drifted key paths")
    if summary["facts_sha256_before"] != summary["facts_sha256_after"]:
        raise SystemExit("the check REWROTE docs/model_facts.json")
    if summary["tracked_file_dirty_lines"] != 0:
        raise SystemExit("the tracked artifact was left dirty")

    shutil.copyfile(drift_log, HERE / "output.log")
    tip = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=True).stdout.strip()
    output_sha = sha256(HERE / "output.log")

    sources = {}
    for name in ("run.sh", "capture.py", "provenance.md"):
        sources[name] = sha256(HERE / name)

    metrics = {
        "bead": "gpu-sim-8kjd",
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "tip": tip,
        "scope": (
            "CPU-only code bead. Measures two facts about the docs/model_facts.json "
            "drift check at this tip: (a) `check_docs_model_numbers.py --full` FAILS "
            "against the committed artifact and names a counted number of drifted "
            "key paths; (b) it does NOT rewrite the tracked artifact and leaves no "
            "dirty file -- which is the defect this bead fixes (a check path used to "
            "leave docs/model_facts.json modified, and 'restore it' was "
            "indistinguishable from discarding a real regeneration)."
        ),
        "result": {
            "drift_key_count": summary["drift_key_count"],
            "drift_keys_listed_in_log": summary["drift_keys_listed"],
            "check_exit_code": summary["rc"],
            "artifact_sha256_before": summary["facts_sha256_before"],
            "artifact_sha256_after": summary["facts_sha256_after"],
            "artifact_unchanged": summary["artifact_unchanged"],
            "tracked_file_dirty_lines": summary["tracked_file_dirty_lines"],
            "wall_s": summary["wall_s"],
            "note": (
                "The listed keys are fewer than the count because the checker ends "
                "the list with '... and N more'; the count is parsed from its own "
                "message and the list length is recorded separately rather than "
                "assumed equal."
            ),
        },
        "not_measured_here": (
            "The neighbors of this fact are NOT re-measured by this bead and no claim "
            "is made about them: the drift values themselves are a measurement "
            "decision for a reviewed regeneration (regenerating with --write on main "
            "is a separate follow-up), and the ~3.5 min cost of --full is why the "
            "gate runs the fast mode that skips it."
        ),
        "evidence": {
            "run_sh": "experiments/gpu-sim-8kjd/run.sh",
            "capture_py": "experiments/gpu-sim-8kjd/capture.py",
            "output_log": "experiments/gpu-sim-8kjd/output.log",
            "output_log_sha256": output_sha,
            "arm_sources_sha256": sources,
            "run_dir": str(run_dir),
            "job_json": "experiments/gpu-sim-8kjd/job.json",
        },
        "gate": (
            "cited in the submission comment; no gate is claimed here"
        ),
    }

    job = {
        "bead": "gpu-sim-8kjd",
        "ts_jobs": [],
        "gpu_used": False,
        "cpu_only": True,
        "why_no_gpu": (
            "the arm runs a Python fact recompute and compares JSON: no device, no "
            "CUDA and no NCCL are touched, so a GPU-queue slot would be wasted and "
            "the job would be killed for ~0% GPU use."
        ),
        "cpu_runs": [{
            "command": "bash experiments/gpu-sim-8kjd/run.sh",
            "exit_code": summary["rc"],
            "wall_s": summary["wall_s"],
            "log": "experiments/gpu-sim-8kjd/output.log",
            "what": (
                "one full recompute (--full): reports "
                f"{summary['drift_key_count']} drifted key paths, does not rewrite "
                "docs/model_facts.json, leaves no dirty file"
            ),
        }],
        "wall_bound_s": 900,
        "wall_bound_note": (
            "the full recompute measured ~3m20s on this box; the 900 s bound exists "
            "so a loaded box cannot be mistaken for a failing arm."
        ),
        "arm_sources_sha256": sources,
        "arm_sources_note": (
            "output.log is the capture of run.sh at this tip; these hashes let a "
            "reader check that the code which produced it is the code in the tree."
        ),
    }

    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (HERE / "job.json").write_text(json.dumps(job, indent=2) + "\n")
    print(json.dumps({"tip": tip, "output_log_sha256": output_sha,
                      "drift_key_count": summary["drift_key_count"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
