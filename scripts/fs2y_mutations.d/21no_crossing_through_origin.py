MUTATIONS = {"21no_crossing_through_origin": 'the "least-squares crossing" becomes target/slope again -- the mislabel the review caught (gpu-sim-21no)'}

def apply(root):
    """Report target/slope as the line's crossing: the two crossings then coincide, which the arm forbids.

    Bound test: tests/test_21no_multiplier.py::GpuSim21noMultiplierTest::
    test_the_crossing_is_the_least_squares_line_not_target_over_slope -- it recomputes (target - intercept)/
    slope from the record's own fit and requires it to differ from the through-origin value.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-21no", "gen_metrics.py")
    text = open(path).read()
    old = '''    k_cross = round((need - intercept) / us_per_pass, 1) if us_per_pass else None'''
    if old not in text:
        raise RuntimeError("21no_crossing_through_origin: the crossing is not where it was")
    open(path, "w").write(text.replace(
        old, '    k_cross = round(need / us_per_pass, 1) if us_per_pass else None  # MUTATED: through-origin', 1))
    return text, path
