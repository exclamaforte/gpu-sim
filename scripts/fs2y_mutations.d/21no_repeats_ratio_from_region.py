MUTATIONS = {"21no_repeats_ratio_from_region": 'the repeats sweep is read from the timed REGION, so repetition looks like a multiplier (gpu-sim-21no)'}

def apply(root):
    """Summarise the repeats sweep with the region time: ratio = region_ms_at_max_m / region_ms_at_m1.

    That ratio is ~16x, so the record would report that repetition raised the work -- the exact confusion the
    sweep exists to rule out. Bound test: tests/test_21no_multiplier.py::GpuSim21noMultiplierTest::
    test_repeating_the_dispatch_does_not_raise_the_marginal_work.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-21no", "gen_metrics.py")
    text = open(path).read()
    old = '''            "ratio_max_over_m1": round(vals[-1][1] / vals[0][1], 3) if vals[0][1] else None,'''
    if old not in text:
        raise RuntimeError("21no_repeats_ratio_from_region: the ratio is not where it was")
    new = '''            "ratio_max_over_m1": round(next(r["scale_ms"] for r in rep if r["cell"] == cell and r["m"] == vals[-1][0]) / next(r["scale_ms"] for r in rep if r["cell"] == cell and r["m"] == 1), 3),  # MUTATED'''
    open(path, "w").write(text.replace(old, new, 1))
    return text, path
