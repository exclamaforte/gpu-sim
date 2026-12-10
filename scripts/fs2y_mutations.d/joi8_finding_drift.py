MUTATIONS = {"joi8_finding_drift": "joi8: drift a FINDING table cell away from metrics.json (gpu-sim-joi8)"}


def apply(root):
    """Restore the exact drift the reviewer caught: 4.73*S written as 3.87*S.

    FINDING.md's before-800 implied traffic disagreed with metrics.json's
    4.733584169948839 while that row's rel cell (1.69) was computed from the
    right number, so nothing in the table itself noticed.  The bound test
    recomputes every cell from the artifact, so under this mutation it must
    fail (gpu-sim-joi8).
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-gj6k", "FINDING.md")
    backup = open(path).read()
    mutated = backup.replace("| 4.73*S |", "| 3.87*S |", 1)
    if mutated == backup:
        raise RuntimeError("joi8_finding_drift: the 4.73*S cell is not where it was")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
