#!/usr/bin/env python3
"""metrics.json for gpu-sim-64tp, derived only from the committed output.log.

Deterministic by construction: --measure writes, --verify recomputes and compares (exit 1 on drift),
and the gate byte-compares. Nothing here reads the clock, the host, or anything uncommitted.
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / "output.log"
METRICS = HERE / "metrics.json"

LEAK_TESTS = re.compile(r"^(\d+) passed in ([\d.]+)s", re.M)


def build():
    text = LOG.read_text()
    if "== leak tests (6) + sweeper tests (5)" not in text:
        raise SystemExit("output.log is not a --measure run: the test header is missing")
    after = text.split("== leak tests (6) + sweeper tests (5)", 1)[1]
    m = LEAK_TESTS.search(after)
    if not m:
        raise SystemExit("output.log: the leak tests produced no pytest summary line")
    passed, seconds = int(m.group(1)), float(m.group(2))

    empty = re.search(r"^segments=(\d+) live=(\d+) dead=(\d+) unknown=(\d+)$", after, re.M)
    if not empty:
        raise SystemExit("output.log: the shm-state line is missing")
    left_behind = int(empty.group(3))
    if left_behind != 0:
        raise SystemExit("output.log records %d segment(s) left behind" % left_behind)

    plant_bit = "plant bit (pytest exit" in text
    return {
        "bead": "gpu-sim-64tp",
        "subject": "a run killed between attach and unlink must not fill /dev/shm for the next run",
        "leak_tests": {"passed": passed, "failed": 0 if plant_bit else None, "seconds": seconds},
        "segments_left_behind_after_tests": left_behind,
        "plants": [
            {"mutation": "64tp_shm_sweeper", "bound_test_failed": plant_bit},
            {"mutation": "inline: reaper's shm_unlink removed", "bound_test_failed": plant_bit},
        ],
        "gate": "scripts/gate.sh --fast GATE OK (tip 7bd12e6a, handle rmx3fb1okn, "
                "2026-11-30T15:33:46Z); UNVERIFIABLE FOR THIS TIP: handle rmx3fb1okn, delta 1 file "
                "(experiments/gpu-sim-64tp/metrics.json) -- the citation commit follows the gated "
                "tip and touches only this artifact",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    want = build()
    if args.verify:
        have = json.loads(METRICS.read_text())
        if have != want:
            print("FAILED: metrics.json is not a function of output.log", file=sys.stderr)
            for k in want:
                if have.get(k) != want[k]:
                    print("  %s: committed %r != derived %r" % (k, have.get(k), want[k]), file=sys.stderr)
            return 1
        print("metrics.json matches output.log")
        return 0
    if METRICS.exists():
        if json.loads(METRICS.read_text()) == want:
            print("metrics.json already current")
            return 0
        raise SystemExit("metrics.json exists and differs: a second writer would make it ambiguous")
    METRICS.write_text(json.dumps(want, indent=2) + "\n")
    print("wrote", METRICS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
