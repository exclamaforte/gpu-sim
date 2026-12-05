#!/usr/bin/env python3
"""gpu-sim-dynw: derive arm_results.json from the harness arms' junit XML.

No hand-typed verdicts: every arm's outcome is read from the testcase the
harness actually ran, and the exit code is passed in from the live process.
Deterministic (testcase names + verdict tags only; pytest's timings are not
read), so a fresh run either reproduces the committed bytes or refuses.

Usage: gen_arm_results.py <junit.xml> <exit_code>
"""
import json
import sys
import xml.etree.ElementTree as ET

# The command is named without the harness checkout's path: a prunable
# worktree must not be cited by an artifact (measured on gpu-sim-9jpn), so the
# checkout is an argument ($HARNESS_ROOT), never a recorded location.
ARMS_COMMAND = ["$HARNESS_PYTHON", "-m", "pytest", "-v",
                "--junitxml=arms.xml", "tests/test_dynw_partial_capture.py"]
ARMS_SUITE = "tests/test_dynw_partial_capture.py"


def build(xml_path, exit_code):
    root = ET.parse(xml_path).getroot()
    arms = {}
    for tc in root.iter("testcase"):
        verdict = "pass"
        for child in tc:
            if child.tag in ("failure", "error"):
                verdict = child.tag
            elif child.tag == "skipped":
                verdict = "skipped"
        arms[tc.get("name")] = verdict
    if not arms:
        raise SystemExit("gen_arm_results: the junit XML names no testcase; "
                         "an empty arm table is not a measurement")
    return {
        "bead": "gpu-sim-dynw",
        "source": ARMS_SUITE,
        "command": ARMS_COMMAND,
        "exit_code": int(exit_code),
        "log": "experiments/gpu-sim-dynw/output.log",
        "arms": dict(sorted(arms.items())),
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(json.dumps(build(sys.argv[1], sys.argv[2]), indent=2))
