MUTATIONS = {'ists_repo_root_walk_guard': 'the reaper walks a checked-out work-tree root and deletes tracked tmp*/ dirs (gpu-sim-ists)'}


def apply(root):
    """Restore the bug: disable the root guard so --root <repo> walks the tree.

    gpu-sim-ists: the default tmp* pattern then matches experiments/*/tmp and
    deletes TRACKED files out of the checkout. The ledger arm invokes the CLI
    with a fake repo root and asserts the tracked tmp/ files survive.
    """
    import os
    path = os.path.join(root, "scripts", "reap_scratch_labs.py")
    backup = open(path).read()
    old = "def _scratch_root_refusal(root):"
    new = ("def _scratch_root_refusal(root):\n"
           "    return None  # MUTATED: repo-root guard disabled")
    if old not in backup:
        raise RuntimeError("ists_repo_root_walk_guard: root guard not found")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("ists_repo_root_walk_guard: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
