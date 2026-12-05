#!/usr/bin/env python3
"""gpu-sim-dynw: derive arm_results.json from the harness arms' verbose log.

No hand-typed verdicts: every arm's outcome is read from the `PASSED`/`FAILED`/
`ERROR`/`SKIPPED` line pytest printed for it, and the exit code is passed in
from the live process. Deterministic (test ids + verdict tokens only), so a
fresh run either reproduces the committed bytes or refuses.

The log is the COMMITTED artifact (output.log), which is what makes the chain
auditable end to end: output.log -> arm_results.json -> metrics.json.

Usage: gen_arm_results.py <log> <exit_code>
"""
import json
import re
import sys

# The command is named without the harness checkout's path: a prunable
# worktree must not be cited by an artifact (measured on gpu-sim-9jpn and
# again on this bead's first submission), so the checkout is an argument
# ($HARNESS_ROOT), never a recorded location.
ARMS_COMMAND = ["$HARNESS_PYTHON", "-m", "pytest", "-v",
                "tests/test_dynw_partial_capture.py"]
ARMS_SUITE = "tests/test_dynw_partial_capture.py"
LINE = re.compile(r"^(\S+::\S+)\s+(PASSED|FAILED|ERROR|SKIPPED)\b", re.M)
VERDICTS = {"PASSED": "pass", "FAILED": "failure", "ERROR": "error",
            "SKIPPED": "skipped"}


def build(log_path, exit_code):
    text = open(log_path, encoding="utf-8", errors="replace").read()
    arms = {}
    for test_id, verdict in LINE.findall(text):
        arms[test_id.split("::", 1)[1]] = VERDICTS[verdict]
    if not arms:
        raise SystemExit("gen_arm_results: the log names no testcase verdict "
                         "(collection error, or pytest did not run with -v); "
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
