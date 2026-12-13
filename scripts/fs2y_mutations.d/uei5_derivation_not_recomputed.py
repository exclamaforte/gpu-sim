MUTATIONS = {'uei5_derivation_not_recomputed': 'the derivation stops checking the sub-records, so a broken sub-record is absorbed into a sane-looking record'}


def apply(root):
    """Make the derivation stop checking: every invariant problem is dropped on the floor.

    The record still LOOKS right (the numbers still come from the sub-records), which is exactly the
    shape this bead refuses: a science claim that cannot tell when its own substrate broke.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-uei5", "gen_metrics.py")
    backup = open(path).read()
    old = "    return record, problems\n"
    new = "    return record, []  # MUTATED: the invariant check is discarded\n"
    if old not in backup:
        raise RuntimeError("uei5_derivation_not_recomputed: the return is not where it was")
    with open(path, "w") as f:
        f.write(backup.replace(old, new, 1))
    return backup, path
