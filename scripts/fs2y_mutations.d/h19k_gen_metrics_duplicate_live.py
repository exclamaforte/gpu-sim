"""h19k: restore the tautological duplicate-line check in 7q3w.3/gen_metrics.py.

tests/test_h19k_followups.py::test_gen_metrics_detects_duplicate_failing_assertion_lines
must fail by ASSERTION when this plant is applied.
"""
import os

MUTATIONS = {
    "h19k_gen_metrics_duplicate_live":
        "h19k: restore the tautological duplicate failing-assertion check",
}

NEW = "    if len(set(first)) != len(first):\n"
OLD = "    if len(first) != len(fails_by_run[1]):\n"


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.3", "gen_metrics.py")
    backup = open(path).read()
    if backup.count(NEW) != 1:
        raise RuntimeError("h19k_gen_metrics_duplicate_live: duplicate check moved")
    mutated = backup.replace(NEW, OLD, 1)
    if mutated == backup:
        raise RuntimeError("h19k_gen_metrics_duplicate_live: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
