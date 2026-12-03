MUTATIONS = {"21no_threshold_all_rows": "21no: the threshold's sigma is taken over every sweep row instead of the 7 filtered empty medians"}

def apply(root):
    """Restore the reviewer's REQUIRED-2 defect: sigma over all rows of the passes sweep (11) instead of the 7
    small-cell single-dispatch empty medians. The threshold moves 2.61 -> 5.93 us.

    Bound test: tests/test_21no_multiplier.py::GpuSim21noMultiplierTest::
    test_the_threshold_is_the_factor_times_the_mad_of_the_seven_medians -- it recomputes the sigma from the
    rows and requires the 7-median sample.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-21no", "gen_metrics.py")
    text = open(path).read()
    old = '''    small_empties = [r["empty_ms"] * 1000.0 for r in pas
                     if r["cell"] == "small" and r["dispatches"] == 1]'''
    if old not in text:
        raise RuntimeError("21no_threshold_all_rows: the filtered sample is not where it was")
    new = '''    small_empties = [r["empty_ms"] * 1000.0 for r in pas]  # MUTATED: every row, not the filtered sample'''
    open(path, "w").write(text.replace(old, new, 1))
    return text, path
