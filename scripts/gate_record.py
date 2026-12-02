#!/usr/bin/env python3
"""Write down WHAT THE GATE RAN, next to its logs (gpu-sim-hkro).

WHY: a gate directory is the evidence a verdict cites, and `scripts/gate.sh --fast` runs every
static stage but SKIPS the ~20 minute pytest suite. Nothing in the directory said so, so
`--fast GATE OK / 15 of 15` was recorded and cited as if it covered the suite -- and on 2026-11-23
it twice did not: gpu-sim-vuoq landed at fc19b058 with a green 15/15 gate whose post-land suite was
4 failed / 1333 passed (repaired by gpu-sim-als2).  The stage count alone cannot distinguish "the
suite passed" from "the suite never ran".

WHAT IT WRITES into the gate's log directory:

  RUN.json          {"mode": "fast"|"full", "suite_ran": bool, "stages_passed": N, ...,
                     "criteria": [...], "tip": <sha>, "started": <utc stamp>}
  skipped_suite     ONLY in fast mode: the plain marker, so `ls` answers the question without
                    parsing JSON ("suite NOT RUN: --fast skipped pytest tests/").

`scripts/check_gate_citation_scope.py` reads these: a citation that points at a gate directory whose
suite did not run has to say so.

Usage:
  python3 scripts/gate_record.py --dir <gate-log-dir> --mode fast|full \\
      --passed N --failed N --advisory N --tip <sha> --started <stamp>
"""
import argparse
import json
import sys
from pathlib import Path

MARKER = "skipped_suite"


def write_record(directory, mode, passed=0, failed=0, advisory=0, tip="unknown", started=""):
    """Write RUN.json (+ the skipped_suite marker in fast mode); returns the paths written."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    fast = mode == "fast"
    doc = {
        "mode": mode,
        "suite_ran": not fast,
        "stages_passed": int(passed),
        "stages_failed": int(failed),
        "advisory": int(advisory),
        "tip": tip,
        "started": started,
        "criteria": (["static stages only: the pytest suite did NOT run"]
                     if fast else ["static stages + the pytest suite"]),
    }
    (d / "RUN.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    written = [d / "RUN.json"]
    marker = d / MARKER
    if fast:
        marker.write_text("suite NOT RUN: --fast skipped pytest tests/ (gpu-sim-hkro)\n")
        written.append(marker)
    elif marker.exists():
        # a re-run in full mode in the same directory must not leave a stale marker behind
        marker.unlink()
    return written


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--mode", required=True, choices=("fast", "full"))
    ap.add_argument("--passed", type=int, default=0)
    ap.add_argument("--failed", type=int, default=0)
    ap.add_argument("--advisory", type=int, default=0)
    ap.add_argument("--tip", default="unknown")
    ap.add_argument("--started", default="")
    a = ap.parse_args(argv)
    for p in write_record(a.dir, a.mode, a.passed, a.failed, a.advisory, a.tip, a.started):
        print("GATE RECORD: wrote %s" % p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
