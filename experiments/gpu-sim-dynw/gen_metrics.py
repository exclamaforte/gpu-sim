#!/usr/bin/env python3
"""gpu-sim-dynw: the record, generated from the committed arm results.

Every number here is derived from experiments/gpu-sim-dynw/arm_results.json,
which gen_arm_results.py derives from the committed arm log (output.log).
Nothing is
hand-typed: the arm verdicts and the exit code are copied from the live run.
Writes metrics.json beside itself (or to argv[1]), and nothing else.

The harness branch is named by REPO + BRANCH, never by sha: a tip from another
repository does not exist here and the artifact scan refuses to cite it
(measured on gpu-sim-9jpn). This bead's recorded tip lives in its bd comment.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build():
    src = json.loads((HERE / "arm_results.json").read_text())
    arms = src["arms"]
    passed = sorted(name for name, v in arms.items() if v == "pass")
    return {
        "bead": "gpu-sim-dynw",
        "gate": ("none -- the change is in the harness repo, whose own branch "
                 "carries its tests; this record's arms are in output.log"),
        "claim": ("a suite TIMEOUT writes its partial child output to the same "
                  "stable capture path the completed run uses, under a PARTIAL "
                  "header naming the budget that was exceeded, and the refusal "
                  "text names that path -- so a timeout says whether it was the "
                  "budget (fwc6) or one hanging test (a test defect)"),
        "not_claimed": ("(i) that the cap itself is right or wrong -- SUITE_HARD_CAP "
                        "is untouched; this change only stops discarding the "
                        "evidence that shows whether the cap was the cause; "
                        "(ii) that the absolute-cap stall path keeps its partial "
                        "output -- it is a different early return in the same "
                        "function and stays as it was, named in FINDING.md; "
                        "(iii) that this record's local generation proves the "
                        "harness fix -- the proof is the harness branch's own "
                        "arms plus the restart the PI drives"),
        "arms": {name: {"n_effective": 1, "verdict": arms[name]}
                 for name in sorted(arms)},
        "arms_passed": len(passed),
        "arms_total": len(arms),
        "arms_exit_code": src["exit_code"],
        "arms_log": src["log"],
        "harness_branch": {"repo": "pi-research-lab", "branch": "lab/gpu-sim-dynw"},
    }


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else (HERE / "metrics.json")
    out.write_text(json.dumps(build(), indent=2) + "\n")
    print("wrote %s" % out)
