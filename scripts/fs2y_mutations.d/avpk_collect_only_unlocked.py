"""Mutation for avpk_collect_only_unlocked (gpu-sim-avpk).

Reverts the per-row `pytest --collect-only` site in check_append_only.py to the
bare subprocess.run it used before gpu-sim-avpk routed it through the per-tree
lock wrapper `_run_pytest`.  The bound test
tests/test_avpk_locked_children.py::test_every_collect_only_and_initial_make_site_runs_through_the_tree_lock_wrapper
asserts that site issues its command through `_run_pytest` with the tree lock
held and never through a bare subprocess.run, so the plant makes it fail by
assertion.

The replacement adds cwd/capture/text arguments, so the target file's byte
length changes (gpu-sim-96uk).
"""

MUTATIONS = {
    "avpk_collect_only_unlocked":
        "avpk: per-row collect-only reverted to bare subprocess.run (bypasses the per-tree lock wrapper)"
}


def apply(root):
    import os
    path = os.path.join(root, "scripts", "check_append_only.py")
    backup = open(path).read()
    old = ('        r = _run_pytest(\n'
           '            [sys.executable, "-m", "pytest", "--collect-only", "-q", target],\n'
           '            root, ROW_TIMEOUTS.get(name, COLLECT_ONLY_TIMEOUT), _child_env())\n')
    new = ('        r = subprocess.run(\n'
           '            [sys.executable, "-m", "pytest", "--collect-only", "-q", target],\n'
           '            cwd=root, capture_output=True, text=True,\n'
           '            timeout=ROW_TIMEOUTS.get(name, COLLECT_ONLY_TIMEOUT), env=_child_env())\n')
    if backup.count(old) != 1:
        raise RuntimeError(
            "avpk_collect_only_unlocked: wrapped collect-only call not found")
    mutated = backup.replace(old, new, 1)
    if mutated == backup or len(mutated) == len(backup):
        raise RuntimeError(
            "avpk_collect_only_unlocked: mutation changed nothing or kept byte length")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
