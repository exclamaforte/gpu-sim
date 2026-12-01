MUTATIONS = {"kme7_budget_below_measurement": "kme7: the walk test's per-test budget is put back under its measurement (the 0.57 s-margin state)"}


def apply(root):
    """Put the override back to a budget the walk cannot finish inside.

    This is the defect gpu-sim-kme7 removed, expressed in the tree: a budget that sits INSIDE the walk's
    load-dependent spread (the walk measures 358 s cold at main 6f5c414a and has been observed anywhere from
    under 300 s to 386 s). tests/test_kme7_per_test_budget.py::test_the_walk_test_has_room_for_its_own_workload
    must then fail BY ASSERTION -- it asserts the budget is at least twice the measurement -- and it fails in
    milliseconds, because it reads the table instead of walking anything.

    The bound test is deliberately the CHEAP one: a plant that reverted the budget and then took 350 s inside
    the append-only walk would multiply the very cost this bead exists to fix.
    """
    import os
    path = os.path.join(root, "conftest.py")
    backup = open(path).read()
    needle = '"test_stage_fails_on_induced_violation_and_leaves_no_worktree": 1200,'
    if needle not in backup:
        raise RuntimeError("kme7_budget_below_measurement mutation did not apply: the override moved")
    with open(path, "w") as f:
        f.write(backup.replace(needle,
                               '"test_stage_fails_on_induced_violation_and_leaves_no_worktree": 300,', 1))
    return backup, path
