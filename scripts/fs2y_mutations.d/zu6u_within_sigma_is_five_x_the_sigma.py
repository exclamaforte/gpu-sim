MUTATIONS = {"zu6u_within_sigma_is_five_x_the_sigma": (
    "within_sigma_us carries 5x the sigma (the threshold's magnitude) under a sigma name: the "
    "sigma-by-value arm fails")}


def apply(root):
    """Put the threshold's magnitude (5 x sigma) under the name `within_sigma_us`.

    The adjacent launch_threshold_us is already 5 x sigma here (sigma > residual, 1.281 > 1.184), so
    a name-only rename looks plausible while `sigma * LAUNCH_FACTOR` no longer equals the threshold.
    Bound test: tests/test_zu6u_sigma_by_value_and_floor_names.py::
    test_within_sigma_is_a_sigma_by_value_and_not_the_threshold
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-6ofy", "gen_metrics.py")
    backup = open(path).read()
    old = '            "within_sigma_us": round(within, 4),'
    if backup.count(old) != 1:
        raise RuntimeError("zu6u_within_sigma_is_five_x_the_sigma: within_sigma_us is not where it was")
    mutated = backup.replace(
        old, '            "within_sigma_us": round(5.0 * within, 4),  # MUTATED: threshold under a sigma name', 1)
    if mutated == backup:
        raise RuntimeError("zu6u_within_sigma_is_five_x_the_sigma: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
