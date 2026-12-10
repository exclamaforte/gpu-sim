MUTATIONS = {"joi8_finding_drift": "joi8: drift a FINDING table cell away from metrics.json (gpu-sim-joi8)"}


def apply(root):
    """Restore the drift the reviewer caught: 4.73*S written as 3.870*S.

    FINDING.md's before-800 implied traffic disagreed with metrics.json's
    4.733584169948839 while that row's rel cell (1.69) was computed from the
    right number, so nothing in the table itself noticed.  The bound test
    recomputes every cell from the artifact, so under this mutation it must
    fail (gpu-sim-joi8).

    The drifted value is written 3.870 rather than 3.87 ON PURPOSE: gpu-sim-96uk's
    invariant requires every registered mutation to change its target's byte
    length, because CPython validates a cached .pyc on (mtime second, size) and a
    same-length apply+restore inside one clock second leaves the RESTORED run
    importing MUTATED code.  The first form of this mutation (4.73 -> 3.87) was
    exactly that shape and reddened row 96uk_mutation_byte_length with
    "restored target did not pass"; 3.870 is the same drift, two bytes longer.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-gj6k", "FINDING.md")
    backup = open(path).read()
    mutated = backup.replace("| 4.73*S |", "| 3.870*S |", 1)
    if mutated == backup:
        raise RuntimeError("joi8_finding_drift: the 4.73*S cell is not where it was")
    if len(mutated.encode()) == len(backup.encode()):
        raise RuntimeError("joi8_finding_drift: the mutation did not change the "
                           "target's byte length (gpu-sim-96uk)")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
