MUTATIONS = {"7dwe_tautological_conjunct_reverted":
             "fl42 gen_metrics usable assertion reverted to include the tautological out[\"usable\"] == out[\"usable\"] conjunct"}


def apply(root):
    """Reinsert the tautological trailing conjunct in experiments/gpu-sim-fl42/gen_metrics.py.

    Bound test: tests/test_7dwe_fl42_doc_nits.py::test_fl42_three_nits_stay_fixed
    -- with the tautology back, the three-nits test fails on its nit-2 assertion.

    The replacement changes the target file's byte length (gpu-sim-96uk) and leaves
    the generated fl42 record byte-identical.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-fl42", "gen_metrics.py")
    backup = open(path).read()
    good = 'assert out["usable"] == d["live_usable"], (i, d, out)'
    bad = ('assert out["usable"] == d["live_usable"] and out["usable"] == out["usable"], '
           '(i, d, out)')
    if backup.count(good) != 1:
        raise RuntimeError(
            "7dwe_tautological_conjunct_reverted: truthful usable assertion not found")
    mutated = backup.replace(good, bad, 1)
    if mutated == backup or len(mutated) == len(backup):
        raise RuntimeError("7dwe_tautological_conjunct_reverted: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
