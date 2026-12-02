MUTATIONS = {"21no_fit_all_points": 'the linear fit swallows the three points inside the floor noise, so "linear" is a word with no range (gpu-sim-21no)'}

def apply(root):
    """Fit from K=1: the fit then includes 1.760 / 0.320 / 2.272 us, which are non-monotone floor noise.

    Bound test: tests/test_21no_multiplier.py::GpuSim21noMultiplierTest::
    test_the_linear_claim_is_bounded_to_its_range_and_carries_its_residuals -- the range must name passes >= 8
    and the residuals must show the line tracks the points.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-21no", "gen_metrics.py")
    text = open(path).read()
    old = '''    FIT_MIN_K = 8'''
    if old not in text:
        raise RuntimeError("21no_fit_all_points: FIT_MIN_K is not where it was")
    open(path, "w").write(text.replace(old, '    FIT_MIN_K = 1  # MUTATED: every point is in the fit', 1))
    return text, path
