MUTATIONS = {"ptr5_floor_divided_by_passes": "the floor is divided by passes, so a cell is admitted for doing more passes (gpu-sim-ptr5)"}


def apply(root):
    """Divide the admission floor by passes -- the exact mistake the mode is shaped to prevent.

    Bound test: tests/test_ptr5_passes_mode.py::test_the_floor_is_compared_with_the_total_not_with_the_per_pass
    -- a 16-pass cell timed at 5 us must stay refused; with the floor divided by 16 it would clear
    a bar of 5.92/16 = 0.37 us.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-8zqr", "measure.py")
    text = open(path).read()
    # anchored on the build_row instance INCLUDING the compute_bound override above it, because the
    # same verdict line also appears in gate_decision, where `passes` is not in scope and a NameError
    # would fail the test for the wrong reason
    old = ("    if compute_bound:\n"
           "        threshold = LAUNCH_FACTOR * residual if residual > 0 else threshold\n"
           "    usable = (kernel_us >= threshold) and (not gc) and (kernel_us > 0)")
    if text.count(old) != 1:
        raise RuntimeError("ptr5_floor_divided_by_passes: the build_row verdict block is not where it "
                           "was (%d hits)" % text.count(old))
    mutated = old.replace("    usable =", "    threshold = threshold / passes  # MUTATED: the floor as a per-pass bar\n    usable =", 1)
    open(path, "w").write(text.replace(old, mutated, 1))
    return text, path
