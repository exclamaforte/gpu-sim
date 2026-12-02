MUTATIONS = {"21no_target_dropped": 'k* loses the 40 us target and collapses to the first point above the noise floor (gpu-sim-21no)'}

def apply(root):
    """Drop the bead's target from the criterion: `need = max(TARGET_US, threshold)` -> `need = threshold`.

    Bound test: tests/test_21no_multiplier.py::GpuSim21noMultiplierTest::
    test_the_multiplier_is_the_first_measured_pass_count_over_the_target -- with the target gone, k* becomes 8
    passes (8.99 us), a cell still inside the floor's own jitter, and the arm dies on the target assertion.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-21no", "gen_metrics.py")
    text = open(path).read()
    old = '    need = max(TARGET_US, threshold_us)'
    if old not in text:
        raise RuntimeError("21no_target_dropped: the criterion is not where it was")
    open(path, "w").write(text.replace(old, '    need = threshold_us  # MUTATED: the target is gone', 1))
    return text, path
