MUTATIONS = {"0yve_dependency_selection_disabled":
             "staleness stage ignores declared depends_on, so a shared-dependency edit stays code-only"}


def apply(root):
    """Disable dependency selection in scripts/check_metrics_staleness.py.

    Bound test: tests/test_0yve_dependency_staleness.py::
    test_changed_shared_dependency_fails_naming_dependent_record -- with
    dependency selection disabled, a branch that edits only the shared
    experiments/gpu-sim-8zqr/measure.py is reported code-only (rc=0) instead
    of failing and naming the stale gpu-sim-qfgy record.

    The replacement changes the file's byte length (gpu-sim-96uk) and the
    checker's other arms (code-only scope, negative control) keep passing.
    """
    import os
    path = os.path.join(root, "scripts", "check_metrics_staleness.py")
    backup = open(path).read()
    old = "        dep_triggers, dep_problems = _dependency_scan(root, changed_repo)"
    new = "        dep_triggers, dep_problems = {}, []  # MUTATED: declared dependencies ignored"
    if backup.count(old) != 1:
        raise RuntimeError(
            "0yve_dependency_selection_disabled: dependency selection line not found")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("0yve_dependency_selection_disabled: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
