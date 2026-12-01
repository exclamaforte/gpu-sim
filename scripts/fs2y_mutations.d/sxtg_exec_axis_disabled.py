"""Disable the exec/import axis of the ledger's self-reference rule (gpu-sim-sxtg).

`_module_execs_checker` is what lets a row bind a test that runs the checker (or its
dependencies) while still refusing the vacuous case, a mutation that edits the checker
itself.  With it returning False the rule can no longer tell an execution from an
in-process import, so the bound predicate test must fail by AssertionError.
"""
MUTATIONS = {
    "sxtg_exec_axis_disabled":
        "the ledger tells an executed checker from an in-process one (gpu-sim-sxtg)",
}


def apply(root):
    import os
    path = os.path.join(root, "scripts", "check_append_only.py")
    with open(path) as f:
        backup = f.read()
    needle = "def _module_execs_checker(root, rel_path):"
    if needle not in backup:
        raise RuntimeError(
            "sxtg_exec_axis_disabled mutation did not apply: the predicate moved")
    mutated = backup.replace(
        needle,
        needle + "\n    return False  # mutation: nothing counts as an execution",
        1)
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
