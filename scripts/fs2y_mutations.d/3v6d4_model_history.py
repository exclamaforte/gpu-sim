"""Break a ratio in the derived record and require the binding test to fail by AssertionError.

The bound test checks that the tree's own engine reproduces the 5o4.5 artifact's tie count, so
the plant changes that row's count from 2 to 3 -- the "someone adjusted the measurement to match
a story" case.  The file stays parseable, so the failure has to be the assertion, not a JSON
error.  (A first version mutated metrics.json's total_x instead and did NOT fail: the row binds
one test, and that test reads model_history.json.  Caught by running the row, not by reading it.)
"""
MUTATIONS = {"3v6d4_model_history": "the record's ratios and tie attribution are bound to the derivation (gpu-sim-3v6d.4)"}


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-3v6d.4", "model_history.json")
    backup = open(path).read()
    # the sensitivity row's tie count, exactly: 2 -> 3
    needle = '"sensitivity_ties": 2'
    mutated = backup.replace(needle, '"sensitivity_ties": 3', 1)
    if mutated == backup:
        raise RuntimeError("3v6d4_model_history mutation did not apply: sensitivity_ties not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
