"""Break a ratio in the derived record and require the binding test to fail by AssertionError.

The test compares metrics.json's decomposition against model_history.json's rows, so changing
15.46 to 16.46 in the record is exactly the "someone edited the prose proportion" case the row
exists for.  A mutation that instead deleted a sentence would also be caught, but this one keeps
the file parseable so the failure has to be the assertion, not a JSON error.
"""
MUTATIONS = {"3v6d4_model_history": "the record's ratios and tie attribution are bound to the derivation (gpu-sim-3v6d.4)"}


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-3v6d.4", "metrics.json")
    backup = open(path).read()
    mutated = backup.replace('"total_x": 15.46', '"total_x": 16.46', 1)
    if mutated == backup:
        raise RuntimeError("3v6d4_model_history mutation did not apply: total_x not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
