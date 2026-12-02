#!/usr/bin/env python3
"""gpu-sim-ueel metrics: derived from output.log only (one writer; --verify writes nothing)."""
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
    "tip is an ancestor of HEAD (records are directories .lab/gate-logs/<tip8>-<timestamp>/), with drift "
    "measured by 'git diff --name-only <tip8>..HEAD'. UNVERIFIABLE FOR THIS TIP by design: handle none; "
    "delta derived at read time, not committed -- a copied derived value goes stale by construction."
)


def _num(text, key):
    m = re.search(r"^%s=(\d+)$" % re.escape(key), text, re.M)
    if not m:
        raise SystemExit("output.log: %s not recorded" % key)
    return int(m.group(1))


def build(text=None):
    text = LOG.read_text() if text is None else text
    # gpu-sim-ueel rework (the reviewer's first rework verdict): NOTHING here restates a constant. "pytest" is
    # the verbatim summary this run's case C printed (so in the CPU-only mode it says the truth -- skipped --
    # next to mode=cpu_fallback and the fallback's own summary), the acceptance flag is the run's own
    # caseC_verdict line, and case A's count is read from case A's line rather than from whichever "N passed"
    # happens to come first in the log.
    verdict = (re.search(r"^caseC_verdict=(\w+)$", text, re.M) or [None, None])[1]
    if verdict != "OK":
        raise SystemExit("make_metrics: the log's own caseC_verdict is %r, not OK -- a run that failed its "
                         "own assertions cannot produce a record" % verdict)
    case_a = re.search(r"^caseA=(\d+) passed", text, re.M)
    if not case_a:
        raise SystemExit("make_metrics: the log carries no verbatim 'caseA=<N> passed' line")
    return {
        "bead": "gpu-sim-ueel",
        "subject": "an overrunning rank must leave no process and no /dev/shm segment",
        # DERIVED, not asserted by fiat (PI RULE B): run.sh prints cpu_only=1 when it exported the empty device
        # list itself, so this field fails when the mode stops being CPU-only instead of repeating a literal.
        "cpu_only": _num(text, "cpu_only") == 1,
        "overrun_reproduced": {
            "hang_return_code": _num(text, "hang_rc"),
            # NO process count: scan_ranks.py counts every process on the HOST running the fake-rank script
            # or the shared hqxw binary, so another tenant's run would change it (PI ruling, 2026-12-02). The
            # teardown test asserts the same property from inside, scoped to the ranks it spawned; the
            # host-wide number stays in output.log as a host_note_* line.
            "segments_for_the_run_after": _num(text, "segments_after"),
            "teardown_message_present": _num(text, "teardown_said"),
        },
        "real_collective_through_the_queue": {
            "pytest": (re.search(r"^caseC=(.+)$", text, re.M) or [None, None])[1],
            # RID-SCOPED (caseC_rid=...): only names this run can produce, so a leftover or a foreign
            # gpusim-hqxw-* segment cannot enter the record. Host-wide counts are host_note_* in output.log.
            "segments_before": _num(text, "segments_before_c"),
            "segments_after": _num(text, "segments_after_c"),
            # the LITERAL job id stays in output.log (it names the run's own submission, which is what the
            # review asked for) but cannot go in metrics.json: the id embeds a timestamp, so a derived
            # record holding it would differ on every run and could never converge under a byte comparison.
            "job_named": 1 if re.search(r"^caseC_job=\d{8}t\d{6}-[0-9a-f]+\.json$", text, re.M) else 0,
            "mode": (re.search(r"^caseC_mode=(\S+)$", text, re.M) or [None, None])[1],
            "cpu_fallback_summary": (re.search(r"^caseC_fallback=(.+)$", text, re.M) or [None, None])[1],
            "case_c_verdict": verdict,
        },
        "teardown_tests_passed": case_a.group(1),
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
