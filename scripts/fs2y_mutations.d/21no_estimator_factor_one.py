MUTATIONS = {"21no_estimator_factor_one": "the qfgy contract's MAD->sigma factor becomes 1.0, so the threshold silently moves (gpu-sim-21no)"}

def apply(root):
    """Replace the 1.4826 contract factor with 1.0: the threshold drops from 2.61 to 1.76 us and the record's
    estimator sentence becomes a claim about a contract it no longer follows.

    Bound test: tests/test_21no_multiplier.py::GpuSim21noMultiplierTest::
    test_the_estimator_factor_is_pinned_to_the_qfgy_contract -- it recomputes the sigma from the rows and
    requires the record's factor to be the contract's.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-21no", "gen_metrics.py")
    text = open(path).read()
    old = '''CONTRACT_FACTOR = 1.4826'''
    if old not in text:
        raise RuntimeError("21no_estimator_factor_one: the factor is not where it was")
    open(path, "w").write(text.replace(old, 'CONTRACT_FACTOR = 1.0  # MUTATED', 1))
    return text, path
