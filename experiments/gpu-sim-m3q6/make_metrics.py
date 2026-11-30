#!/usr/bin/env python3
"""Write experiments/gpu-sim-m3q6/{metrics.json,output.log} from the recorded plant log.

One writer, deterministic: every number here is read out of plant.log, so a re-run either
reproduces the file byte for byte or disagrees with the committed log and says so.

  make_metrics.py            write metrics.json + output.log
  make_metrics.py --verify   recompute and compare with what is committed; write nothing
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / "plant.log"
METRICS = HERE / "metrics.json"
OUTPUT = HERE / "output.log"

PINNED_TEST = ("tests/test_m3q6_ledger_rows.py::TestM3q6LedgerRows."
               "test_an_archived_row_is_in_neither_set")


def parse():
    text = LOG.read_text()
    red_half, _, green_half = text.partition("== rule restored")
    red_fail = re.search(r"(\d+) failed, (\d+) passed in ([\d.]+)s", red_half)
    green_pass = re.search(r"(\d+) passed in ([\d.]+)s", green_half)
    if not red_fail or not green_pass:
        raise SystemExit("plant.log does not carry both halves; re-run run.sh --measure")
    planted_walk_ok = "OK: append-only check passed" in red_half
    restored_walk_ok = "OK: append-only check passed" in green_half
    return {
        "pre_fix_rule_restored": {
            "tests_failed": int(red_fail.group(1)),
            "tests_passed": int(red_fail.group(2)),
            "seconds": float(red_fail.group(3)),
            "bound_test_failed": PINNED_TEST.rsplit(".", 1)[-1] in red_half,
            "real_walk_verdict": "OK (masked)" if planted_walk_ok else "LOST ROW",
        },
        "rule_in_place": {
            "tests_passed": int(green_pass.group(1)),
            "seconds": float(green_pass.group(2)),
            "real_walk_verdict": "OK" if restored_walk_ok else "LOST ROW",
        },
    }


def document(m):
    return {
        "bead": "gpu-sim-m3q6",
        "title": "the ledger loss check and the ledger loader enumerate the ledger the same way",
        "cpu_only": True,
        "why_no_gpu": ("a static enumeration rule: the two readers either agree about which files "
                       "are ledger rows or they do not, and that is decided by parsing a tree"),
        "cpu_runs": [{
            "what": "pre-fix rule restored in scripts/ledger_rows.py; the same checks re-run",
            "exit_code": 1 if m["pre_fix_rule_restored"]["tests_failed"] else 0,
            "log": "plant.log (first half)",
        }, {
            "what": "rule in place; the same checks re-run",
            "exit_code": 0,
            "log": "plant.log (second half)",
        }],
        **m,
        "masking": ("on this tree the REAL walk reports OK either way: tests/fs2y_ledger_meta.json "
                    "retires als2_fixture_shape and check_ledger() subtracts the retired set before "
                    "comparing, so the recursive base read never reaches the comparison. The red half "
                    "is the scratch repository, which is the state a reviewer is in before the meta "
                    "entry exists, and the harness copy of the check reads retirements from the "
                    "deleted tests/fs2y_ledger.json, so it hits the defect on every submission."),
        # gpu-sim-dliz: every artifact must cite the gate that covers it.  This file cannot
        # name its own tip (the tip is created after the file), so it declares that plainly
        # rather than citing a hash that would be a lie by the time anyone reads it.
        "gate": ("UNVERIFIABLE FOR THIS TIP: handle none; the gate that covers this change is "
                 "the one this commit is submitted under, so this file cannot name its own tip; "
                 "delta unavailable for that reason. The gate's own log for the last code tip is "
                 "committed beside this file as gate.log (GATE OK, DIRTY-AT-START none)."),
        "reading_order": ["plant.log", "FINDINGS.md"],
    }


def main(argv):
    m = parse()
    doc = document(m)
    body = json.dumps(doc, indent=2, sort_keys=False) + "\n"
    output = LOG.read_text()
    if "--verify" in argv:
        ok = (METRICS.exists() and METRICS.read_text() == body
              and OUTPUT.exists() and OUTPUT.read_text() == output)
        print("OK: metrics.json and output.log match the committed plant.log" if ok else
              "FAIL: metrics.json/output.log do not match plant.log (re-run without --verify)")
        return 0 if ok else 1
    METRICS.write_text(body)
    OUTPUT.write_text(output)
    print(f"wrote {METRICS.name} + {OUTPUT.name}: "
          f"pre-fix {m['pre_fix_rule_restored']['tests_failed']} failed / "
          f"{m['pre_fix_rule_restored']['tests_passed']} passed, "
          f"restored {m['rule_in_place']['tests_passed']} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
