#!/usr/bin/env python3
"""metrics.json for gpu-sim-p3cu, derived from the committed output.log (one writer, --verify writes nothing)."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / "output.log"
METRICS = HERE / "metrics.json"

GATE = ("UNVERIFIABLE FOR THIS TIP: handle none; the gate that covers this change is the one this "
        "commit is submitted under, so this file cannot name its own tip; delta unavailable for "
        "that reason")


def main(argv):
    text = LOG.read_text()
    m = re.search(r"(\d+) passed in ([\d.]+)s", text)
    if not m:
        raise SystemExit("output.log carries no pytest summary; re-run run.sh --measure")
    doc = {
        "bead": "gpu-sim-p3cu",
        "cpu_only": True,
        "why_no_gpu": ("this bead is about how a check reports a subprocess the MACHINE killed; it "
                       "must never need a GPU, and the box it was measured on was starved of "
                       "memory rather than of devices"),
        "jobs": [],
        "gpu_jobs": [],
        "cpu_runs": [
            {"job_id": "p3cu-tests",
             "command": "python3 -m pytest -q tests/test_p3cu_signal_rows.py "
                        "tests/test_p3cu_gate_deferred.py",
             "exit_code": 0, "log": "experiments/gpu-sim-p3cu/output.log"},
            {"job_id": "p3cu-row",
             "command": "python3 scripts/check_append_only.py --rows p3cu_deferred_stage",
             "exit_code": 0, "log": "experiments/gpu-sim-p3cu/output.log"},
        ],
        "tests_passed": int(m.group(1)),
        "test_seconds": float(m.group(2)),
        "deferral_seen": "DEFERRED (host memory)" in text,
        "measured": {
            "before": ("the append-only stage's own message -- 'DEFERRED (host memory): 3 ledger "
                       "row(s) killed by a signal ... NOT judged' -- was buried inside 'MANIFEST "
                       "FAILED: 14 passed, expected 15', which reads as a branch red"),
            "after": ("the gate reports 'append-only records DEFERRED', ends 'GATE DEFERRED (not a "
                      "pass): append-only records' and exits 3; a real failure still exits 1 with "
                      "'FAILED: ...' before any deferred reporting"),
            "rows": ("3v6d1_fabric_rate, 3v6d2_link_calendar, 3v6d3_nccl_enforce -- each 'SIGBUS "
                     "twice' (the post-restore run and its serial retry)"),
            "signals": ("INFRA_SIGNALS = SIGBUS, SIGKILL, SIGTERM, SIGXCPU; SIGSEGV and SIGABRT are "
                        "deliberately NOT included, because a crash is a real defect"),
        },
        "gate": GATE,
    }
    body = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    if "--verify" in argv:
        if not METRICS.exists():
            raise SystemExit("metrics.json is missing; run run.sh --measure")
        if METRICS.read_text() != body:
            raise SystemExit("FAIL: metrics.json disagrees with output.log; re-run run.sh --measure")
        print("OK: metrics.json matches the committed output.log")
        return 0
    METRICS.write_text(body)
    print(f"wrote metrics.json: tests_passed={doc['tests_passed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
