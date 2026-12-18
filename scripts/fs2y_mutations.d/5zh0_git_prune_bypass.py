MUTATIONS = {"5zh0_git_prune_bypass": (
    "5zh0: walker descends into checked-out .git trees under an allowed root")}


def apply(root):
    """Drop the `.git` prune in _walk_matching (gpu-sim-5zh0 committed arm).

    Bound test: tests/test_ists_reap_scratch_root.py::
    test_dirs_containing_git_below_allowed_root_survive_and_old_scratch_is_reaped.
    With the prune disabled, a pattern-named tmp-clone (containing .git) and
    nested-clone/tmp-inside are yielded as scratch and deleted; the restored run
    passes. The replacement changes the target's byte length (gpu-sim-96uk).
    """
    import os
    path = os.path.join(root, "scripts", "reap_scratch_labs.py")
    backup = open(path).read()
    old = ('        if (path / ".git").exists():\n'
           '            continue')
    new = ('        if False and (path / ".git").exists():\n'
           '            continue  # MUTATED: gpu-sim-5zh0 descends into .git trees')
    if backup.count(old) != 1:
        raise RuntimeError("5zh0_git_prune_bypass: .git prune anchor not found uniquely")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("5zh0_git_prune_bypass: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
