#!/usr/bin/env python3
"""gpu-sim-d2jc metrics: derived from output.log only (one writer; --verify writes nothing)."""
import argparse
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
LOG, METRICS = HERE / "output.log", HERE / "metrics.json"

GATE_RULE = (
    "scripts/gate.sh --fast runs in the pre-submit at the tip being submitted; this record commits the "
    "RULE, not the result. Derive it at read time: the newest GATE OK record under .lab/gate-logs whose "
    "tip is an ancestor of HEAD (directories .lab/gate-logs/<tip8>-<timestamp>/), with drift measured by "
    "'git diff --name-only <tip8>..HEAD'. UNVERIFIABLE FOR THIS TIP by design: handle none; delta derived "
    "at read time, not committed."
)


def build():
    t = LOG.read_text()
    g = lambda k: int((re.search(r"^%s=(\d+)$" % k, t, re.M) or [None, 0])[1])
    return {
        "bead": "gpu-sim-d2jc",
        "subject": "the rb66 plant must fail the bound test by ASSERTION, not by a fixture exception",
        "cpu_only": True,
        "unmutated": re.search(r"^caseA=(\d+) passed", t, re.M).group(1) + " passed",
        "new_plant": {
            "bound_test_assertion_failures": g("caseB_assertion"),
            "assertion_error_lines": g("caseB_assertion_error"),
            "failures_from_exceptions": g("caseB_exception_failures"),
        },
        "pre_fix_plant": {
            "tests_failed": g("caseC_failed"),
            "calledprocesserror_mentions": g("caseC_calledprocess"),
            "verdict": "the FIXTURE broke; nothing was asserted about the property",
        },
        "restored": re.search(r"^caseD=(\d+) passed", t, re.M).group(1) + " passed",
        "acceptance": {
            "plant_fails_by_assertion": g("caseB_assertion") == 1 and g("caseB_exception_failures") == 0,
            "measurement_left_nothing_behind": "passed" in re.search(r"^caseD=.*$", t, re.M).group(0),
        },
        "gate": GATE_RULE,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    want = build()
    if a.verify:
        have = json.loads(METRICS.read_text())
        if have != want:
            print("FAILED: metrics.json is not a function of output.log", file=sys.stderr)
            return 1
        print("metrics.json matches output.log")
        return 0
    METRICS.write_text(json.dumps(want, indent=2) + "\n")
    print("wrote metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
