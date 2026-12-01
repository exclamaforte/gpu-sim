#!/usr/bin/env python3
"""gpu-sim-96l8 metrics: derived from output.log only (one writer; --verify writes nothing)."""
import argparse, json, pathlib, re, sys
HERE = pathlib.Path(__file__).resolve().parent
LOG, METRICS = HERE / "output.log", HERE / "metrics.json"
GATE_RULE = (
    "scripts/gate.sh --fast (which now runs the 'metrics staleness' stage) runs in the pre-submit at the "
    "tip being submitted; this record commits the RULE, not the result. Derive it at read time: the "
    "newest GATE OK record under .lab/gate-logs whose tip is an ancestor of HEAD (directories "
    ".lab/gate-logs/<tip8>-<timestamp>/), with drift measured by 'git diff --name-only <tip8>..HEAD'. "
    "UNVERIFIABLE FOR THIS TIP by design: handle none; delta derived at read time, not committed.")


def build():
    t = LOG.read_text()
    g = lambda k: int((re.search(r"^%s=(\d+)$" % k, t, re.M) or [None, 0])[1])
    return {
        "bead": "gpu-sim-96l8",
        "subject": "the gate must re-execute an artifact's MEASURING mode; a stale record must fail",
        "cpu_only": True,
        "stale_artifact": {"checker_exit": g("caseA_rc"),
                           "names_the_record_as_not_this_tree_s": g("caseA_says_stale"),
                           "left_tree_dirty_lines": g("caseA_left_tree_clean")},
        "matching_artifact": {"checker_exit": g("caseB_rc")},
        "undeclared_measuring_mode": {"checker_exit": g("caseC_rc"),
                                      "says_no_declaration": g("caseC_says_no_declaration")},
        "stage_present_in_gate_sh": bool(g("caseD_stage_wired")),
        "tests_passed": g("caseE_passed"),
        "acceptance": {
            "gate_fails_on_a_deliberately_stale_artifact": g("caseA_rc") == 1 and g("caseA_says_stale") == 1,
            "no_vacuous_pass_without_a_measurement": g("caseC_rc") == 1,
            "a_refusal_does_not_edit_the_tree": g("caseA_left_tree_clean") == 0,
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
            for k in want:
                if have.get(k) != want[k]:
                    print("  %s: committed %r != derived %r" % (k, have.get(k), want[k]), file=sys.stderr)
            return 1
        print("metrics.json matches output.log")
        return 0
    METRICS.write_text(json.dumps(want, indent=2) + "\n")
    print("wrote metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
