#!/usr/bin/env python3
"""gpu-sim-o9et metrics: derived from output.log only (one writer; --verify writes nothing)."""
import argparse, json, pathlib, re, sys
HERE = pathlib.Path(__file__).resolve().parent
LOG, METRICS = HERE / "output.log", HERE / "metrics.json"
GATE_RULE = (
    "scripts/gate.sh --fast runs in the pre-submit at the tip being submitted; this record commits the "
    "RULE, not the result. Derive it at read time: the newest GATE OK record under .lab/gate-logs whose "
    "tip is an ancestor of HEAD (directories .lab/gate-logs/<tip8>-<timestamp>/), with drift measured by "
    "'git diff --name-only <tip8>..HEAD'. UNVERIFIABLE FOR THIS TIP by design: handle none; delta derived "
    "at read time, not committed.")


def build():
    t = LOG.read_text()
    g = lambda k: int((re.search(r"^%s=(\d+)$" % k, t, re.M) or [None, 0])[1])
    classified = (re.search(r"^caseA_classified=(.+)$", t, re.M) or [None, ""])[1].strip()
    return {
        "bead": "gpu-sim-o9et",
        "subject": "a build that fails through a shell helper must be named a BUILD error, not counted as a bite",
        "cpu_only": True,
        "real_pytest_run_with_a_shell_build_helper": {
            "classified_as": classified[:60],
            "is_a_build_error": g("caseA_is_build_error"),
            "pytest_failed": g("caseA_pytest_failed"),
            "compiler_diagnostic_in_captured_output": g("caseA_had_no_diagnostic"),
        },
        "pre_fix_classifier_same_output": {
            "named": g("caseB_is_named"),
            "verdict": "unclassified, i.e. the walk counted it as the plant biting",
        },
        "negative_shapes": {"git_fixture_unnamed": g("caseC_git_unnamed"),
                            "shell_test_runner_unnamed": g("caseC_runner_unnamed")},
        "classifier_tests_passed": g("caseD_passed"),
        "acceptance": {
            "shell_mediated_build_is_not_a_bite": g("caseA_is_build_error") == 1 and g("caseB_is_named") == 0,
            "the_mirror_image_stays_unnamed": g("caseC_git_unnamed") == 1 and g("caseC_runner_unnamed") == 1,
            "no_compiler_diagnostic_was_available": g("caseA_had_no_diagnostic") == 0,
            # case D is an ACCEPTANCE, not a note: a tree where the classifier tests cannot run (missing
            # libfakegpu makes conftest kill collection) used to record 0 and still print RUN OK.
            "classifier_tests_all_passed": g("caseD_passed") == 12,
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
