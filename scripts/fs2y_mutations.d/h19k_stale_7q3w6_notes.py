"""h19k: restore the stale dmabuf wording in 7q3w.6/NOTES.md (doc-only fix).

tests/test_h19k_followups.py::test_7q3w6_notes_reports_probe_only must fail by
ASSERTION when this plant is applied.
"""
import os

MUTATIONS = {
    "h19k_stale_7q3w6_notes":
        "h19k: restore the stale NOT EXERCISED wording in 7q3w.6 NOTES.md",
}

NEW = "That arm's dmabuf evidence is\nPROBE ONLY: its capability probe calls"
OLD = "That arm's dmabuf evidence is\nNOT EXERCISED: its capability probe calls"


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.6", "NOTES.md")
    backup = open(path).read()
    if backup.count(NEW) != 1:
        raise RuntimeError("h19k_stale_7q3w6_notes: NOTES PROBE ONLY sentence moved")
    mutated = backup.replace(NEW, OLD, 1)
    if mutated == backup:
        raise RuntimeError("h19k_stale_7q3w6_notes: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
