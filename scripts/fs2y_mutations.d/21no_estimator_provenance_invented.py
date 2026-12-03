MUTATIONS = {"21no_estimator_provenance_invented": 'the record claims it CALLED the qfgy estimator in a tree that does not carry it (invented provenance, gpu-sim-21no)'}

def apply(root):
    """Make the provenance lie: always report 'called: ...robust_sigma_us', whatever the tree has.

    This is the defect the PI ruling names -- a record naming a function absent at its commit as if it had been
    called. Bound test: tests/test_21no_multiplier.py::GpuSim21noMultiplierTest::
    test_if_the_tree_defines_the_estimator_the_record_must_call_it (PI's future-facing arm): the tree does NOT
    define it, so a 'called:' provenance must FAIL -- and the absent-case arm fails on the same lie.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-21no", "gen_metrics.py")
    text = open(path).read()
    old = '''    if fn is None:
        return (CONTRACT_FACTOR,'''
    if old not in text:
        raise RuntimeError("21no_estimator_provenance_invented: the absent branch is not where it was")
    new = '''    if fn is None:
        return (CONTRACT_FACTOR, "called: experiments/gpu-sim-8zqr/measure.py:robust_sigma_us")  # MUTATED: invented'''
    open(path, "w").write(text.replace(old, new + "\n        return (CONTRACT_FACTOR,", 1))
    return text, path
