MUTATIONS = {"21no_provenance_flat": "21no: the provenance says the same thing whether the estimator is present or absent, so the record can lie"}

def apply(root):
    """Return the fallback sentence in BOTH states: the record then claims the constant even when the tree
    carries the function and it was called.

    Bound test: tests/test_21no_multiplier.py::GpuSim21noMultiplierTest::
    test_the_provenance_is_computed_and_the_absent_case_is_reachable -- the stub-with-function case requires
    'called:' and the stub's 3.0 factor, so a flat provenance fails.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-21no", "gen_metrics.py")
    text = open(path).read()
    start = text.find("    return (round(fn(")
    if start < 0:
        raise RuntimeError("21no_provenance_flat: the called branch is not where it was")
    # The called branch returns a two-line tuple ending with `factor" % <name>)`, where <name> was
    # `path` when this recipe was written and is `shown` after the provenance began rendering the
    # module repo-relative. Anchor on the tuple's LAST line by content, not by that variable name.
    marker = text.find('factor" % ', start)
    if marker < 0:
        raise RuntimeError("21no_provenance_flat: the called branch does not end with a factor name")
    end = text.index("\n", marker)
    new = ('    return (CONTRACT_FACTOR, "contract-constant: MUTATED (the call result is discarded)")\n')
    open(path, "w").write(text[:start] + new + text[end + 1:])
    return text, path
