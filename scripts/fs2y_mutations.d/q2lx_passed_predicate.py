"""q2lx: restore the old "passed," id predicate that prints a false header on comma summaries."""
import os

MUTATIONS = {
    "q2lx_passed_predicate":
        "q2lx restore passed, id predicate that adds a false header on comma summaries (gpu-sim-q2lx)",
}

TARGET = '''               if re.match(r"^(FAILED|ERROR) ", ln)
               or "failed," in ln
               or "error during collection" in ln]
'''

REPLACEMENT = '''               if re.match(r"^(FAILED|ERROR) ", ln)
               or "failed," in ln or "passed," in ln  # MUTATION: old passed, predicate
               or "error during collection" in ln]
'''


def apply(root):
    path = os.path.join(root, "scripts", "gate_stage_report.py")
    backup = open(path).read()
    if backup.count(TARGET) != 1:
        raise RuntimeError("q2lx_passed_predicate: id predicate anchor moved")
    mutated = backup.replace(TARGET, REPLACEMENT, 1)
    if mutated == backup:
        raise RuntimeError("q2lx_passed_predicate: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
