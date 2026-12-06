MUTATIONS = {"ypdk_tally": "ypdk verification tally in checker (gpu-sim-ypdk)"}

def apply(root):
    """Mutation for ypdk_tally: the checker still prints a tally, but it counts ZERO plants.

    Reviewer's rework item (2026-11-19, verdict at d3a7072e): the registered plant DELETED the print block, so
    the row could only detect a literal disappearing -- it proved nothing about the tally being right. This
    plant keeps the arithmetic-shaped code and the print, and corrupts the count, which is the defect the row
    exists for: a tally that reports the wrong coverage is worse than no tally, because it is read as evidence.

    Bound node: tests/test_ypdk_tally.py::test_tally_function_exact_line (the row names it). It asserts the
    exact line including "plants 2/4", so it must fail BY ASSERTION here -- and the old binding,
    test_tally_printed, must still PASS, which is precisely why the row was rebound.
    """
    import os
    path = os.path.join(root, "scripts", "check_append_only.py")
    backup = open(path).read()
    old = ('    n_plant = sum(1 for e in entries '
           'if e.get("verification") == "mutation_plant")')
    if old not in backup:
        raise RuntimeError("ypdk tally mutation anchor not found")
    new = '    n_plant = 0  # MUTATED: the tally stops counting plants'
    with open(path, "w") as f:
        f.write(backup.replace(old, new, 1))
    return backup, path
