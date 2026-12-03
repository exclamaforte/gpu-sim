MUTATIONS = {"21no_independence_wrong_ref": 'the region-length independence check compares against a DIFFERENT pass count, so agreement is noise (gpu-sim-21no)'}

def apply(root):
    """Point the independence reference at K=32 instead of the row's own K=64: 81.852 vs 39.424 us.

    Bound test: tests/test_21no_multiplier.py::GpuSim21noMultiplierTest::
    test_the_region_length_does_not_change_the_marginal_work -- it requires the reference to be a measured
    one-dispatch point AT THE SAME pass count, so a wrong reference cannot pass as "within 5%".
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-21no", "gen_metrics.py")
    text = open(path).read()
    old = '''    indep_ref = dict(small).get(indep_k) if indep_k is not None else None'''
    if old not in text:
        raise RuntimeError("21no_independence_wrong_ref: the reference is not where it was")
    new = '''    indep_ref = dict(small).get(32)  # MUTATED: the wrong pass count'''
    open(path, "w").write(text.replace(old, new, 1))
    return text, path
