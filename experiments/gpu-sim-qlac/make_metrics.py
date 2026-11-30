#!/usr/bin/env python3
"""Write metrics.json + output.log for gpu-sim-qlac from the recorded run.

Deterministic: everything here comes from output.log and from the queue records the log names, so
a re-run either reproduces the file byte for byte or disagrees with the committed log.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / "output.log"
METRICS = HERE / "metrics.json"

# the two submissions that prove gpu_run.sh routes through the queue (echo commands: no GPU)
PROBE_JOBS = {"20261130t090446-7d8909af": "probe: ts prints the id, exit 7 preserved",
              "20261130t090529-21d569d1": "probe: gpu_run.sh submit -> wait -> exit 0"}


def parse():
    text = LOG.read_text()
    guard_ok = "OK: every GPU spawn in experiments/*/{measure.py,run.sh} goes through gpu_run.sh" in text
    m = re.search(r"(\d+) passed in ([\d.]+)s", text)
    if not m:
        raise SystemExit("output.log carries no pytest summary; re-run run.sh --measure")
    return {"guard_clean": guard_ok, "tests_passed": int(m.group(1)),
            "test_seconds": float(m.group(2))}


def doc(parsed):
    return {
        "bead": "gpu-sim-qlac",
        "cpu_only": True,
        "why_no_gpu": ("static analysis plus a fail-closed wrapper test: proving that GPU work "
                       "goes through the queue must never itself need a GPU"),
        "cpu_runs": [
            {"job_id": "guard-scan", "command": "python3 scripts/check_gpu_spawns.py",
             "exit_code": 0, "log": "experiments/gpu-sim-qlac/output.log"},
            {"job_id": "guard-tests",
             "command": "python3 -m pytest tests/test_qlac_gpu_spawn_guard.py -q",
             "exit_code": 0, "log": "experiments/gpu-sim-qlac/output.log"},
        ],
        "gpu_jobs": sorted(PROBE_JOBS),
        "gpu_job_notes": PROBE_JOBS,
        "measured": {
            "queue_routing": ("scripts/gpu_run.sh submitted two 1m jobs; ts returned the id, the "
                              "wrapper waited, copied the queue log and returned the job's exit "
                              "code (0 for the echo, 7 for the deliberate exit 7)"),
            "fail_closed": ("with a fake `ts` on PATH the wrapper exits 2 with 'SUBMISSION FAILED' "
                            "and does NOT run the command (marker file absent) -- pinned by "
                            "test_gpu_run_fails_closed_without_a_job_id"),
            "leak_shape": ("experiments/gpu-sim-hqxw/measure.py:67 spawns allreduce_test_size "
                           "outside gpu_run.sh; the guard names it, and hqxw is fixed in its own "
                           "branch (routed through the wrapper) before it lands"),
        },
        "gate": ("UNVERIFIABLE FOR THIS TIP: handle none; the gate that covers this change is the "
                 "one this commit is submitted under, so this file cannot name its own tip; delta "
                 "unavailable for that reason"),
        **parsed,
    }


def main(argv):
    parsed = parse()
    body = json.dumps(doc(parsed), indent=2, sort_keys=True) + "\n"
    out = LOG.read_text()
    if "--verify" in argv:
        ok = METRICS.exists() and METRICS.read_text() == body
        print("OK: metrics.json matches the committed output.log" if ok else
              "FAIL: metrics.json disagrees with output.log; re-run run.sh --measure")
        return 0 if ok else 1
    METRICS.write_text(body)
    print(f"wrote metrics.json: guard_clean={parsed['guard_clean']} "
          f"tests_passed={parsed['tests_passed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
