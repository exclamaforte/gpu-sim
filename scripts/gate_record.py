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
                     "criteria": [...], "tip": <sha>, "started": <utc stamp>,
                     "aborted_early": "<guard label> [scripts/gate.sh:<line>]" (ONLY when
                     the gate refused before the stage loop),
                     "stages": [{"name": ..., "outcome": "pass"|"fail"|"deferred"|"advisory"}, ...],
                     "expected_stages": N}   # how many declared stages this mode runs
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


def write_record(directory, mode, passed=0, failed=0, advisory=0, tip="unknown",
                 started="", suite_ran=None, aborted_early=None, stages=None,
                 expected_stages=None):
    """Write RUN.json (+ the skipped_suite marker when the suite did NOT run).

    `suite_ran` is the ACTUAL fact, not a function of the mode: a full-mode gate
    that aborted before the suite stage never ran pytest either, and a record
    that claims otherwise is the same overclaim as an unqualified --fast
    citation. None means 'derive from the mode' (the CLI's old behaviour, kept
    for callers that have nothing better); gate.sh passes the measured value.
    """
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    if suite_ran is None:
        suite_ran = mode == "full"
    suite_ran = bool(suite_ran)
    doc = {
        "mode": mode,
        "suite_ran": suite_ran,
        "stages_passed": int(passed),
        "stages_failed": int(failed),
        "advisory": int(advisory),
        "tip": tip,
        "started": started,
        "criteria": (["static stages only: the pytest suite did NOT run"]
                     if not suite_ran else
                     ["static stages + the pytest suite"]),
    }
    if aborted_early:
        doc["aborted_early"] = str(aborted_early)
    if stages is not None:
        doc["stages"] = [{"name": str(n), "outcome": str(o)} for n, o in stages]
    if expected_stages is not None:
        doc["expected_stages"] = int(expected_stages)
    (d / "RUN.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    written = [d / "RUN.json"]
    marker = d / MARKER
    if not suite_ran:
        marker.write_text("suite NOT RUN: the pytest suite did not run in this gate "
                          "(gpu-sim-hkro)\n")
        written.append(marker)
    elif marker.exists():
        # a re-run in full mode in the same directory must not leave a stale marker behind
        marker.unlink()
    return written


def _slug(name):
    """The stage-log filename gate.sh's run_hard writes: spaces and slashes to _, then alnum/_/- only."""
    import re
    return re.sub(r"[^A-Za-z0-9_-]", "", str(name).replace(" ", "_").replace("/", "_"))


def is_landable(doc, directory=None):
    """Can a land predicate rest on this record? (gpu-sim-hkro, PI 2026-12-06)

    THE RULE: land requires suite_ran, OR (fast mode with aborted_early ABSENT
    and stages_passed > 0). A record with stages_passed == 0 and no aborted_early
    reason is UNVERIFIABLE -- it cannot tell "nothing ran because I refused" from
    "nothing ran because there was nothing to run", and the 18:48 records proved
    a reader cannot either. Same rule as "a pass whose suite you cannot see is
    not a pass", one level down: a pass whose STAGES you cannot count is not one.

    Returns (ok, reason).
    """
    if doc.get("aborted_early"):
        reason = doc["aborted_early"]
    if reason:
        return False, "the gate aborted before the stage loop: %s" % reason
    if doc.get("mode") == "fast" and int(doc.get("stages_passed") or 0) > 0:
        return True, "fast mode: %d static stage(s) ran, the suite was not required" % int(doc["stages_passed"])
    return False, ("UNVERIFIABLE: %d stage(s) ran and the record carries no aborted_early "
                   "reason -- a stopped gate and an empty run look identical"
                   % int(doc.get("stages_passed") or 0))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--mode", required=True, choices=("fast", "full"))
    ap.add_argument("--suite-ran", choices=("true", "false"), default=None,
                    help="whether the pytest suite ACTUALLY ran; default: mode == full")
    ap.add_argument("--passed", type=int, default=0)
    ap.add_argument("--failed", type=int, default=0)
    ap.add_argument("--advisory", type=int, default=0)
    ap.add_argument("--tip", default="unknown")
    ap.add_argument("--started", default="")
    ap.add_argument("--stage", action="append", default=None, metavar="NAME|OUTCOME",
                    help="one executed stage (repeatable); outcome pass/fail/deferred/advisory")
    ap.add_argument("--expected-stages", type=int, default=None,
                    help="how many declared stages this mode runs")
    ap.add_argument("--aborted-early", default=None,
                    help="the guard label + call site when the gate stopped before the stage loop")
    a = ap.parse_args(argv)
    ran = None if a.suite_ran is None else (a.suite_ran == "true")
    stages = None
    if a.stage:
        stages = []
        for raw in a.stage:
            name, sep, outcome = raw.partition("|")
            if not sep:
                ap.error("--stage expects NAME|OUTCOME, got %r" % raw)
            stages.append((name, outcome))
    for p in write_record(a.dir, a.mode, a.passed, a.failed, a.advisory, a.tip,
                          a.started, suite_ran=ran, aborted_early=a.aborted_early,
                          stages=stages, expected_stages=a.expected_stages):
        print("GATE RECORD: wrote %s" % p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
