MUTATIONS = {"yq4z_bare_exec_registry": 'yq4z: the registry resolves its shards from __file__ only, so a bare exec loads none'}


def apply(root):
    """Put the __file__-only resolution back -- the pre-submit's bare exec then loads nothing.

    With it,
    tests/test_yq4z_mutation_registry_loading.py::test_a_bare_exec_with_the_repo_as_cwd_loads_every_shard
    fails BY ASSERTION (the exec raises NameError, so the child exits nonzero and the count is never
    printed): not a run that fails to happen.
    """
    import os
    path = os.path.join(root, "scripts", "fs2y_mutations.py")
    backup = open(path).read()
    needle = '    g = globals()\n    if "__file__" in g:\n        return os.path.dirname(os.path.abspath(g["__file__"])), "__file__"'
    if needle not in backup:
        raise RuntimeError("yq4z_bare_exec_registry mutation did not apply: the resolver moved")
    pre_fix = '    return os.path.dirname(os.path.abspath(__file__)), "__file__"  # PRE-FIX'
    with open(path, "w") as f:
        f.write(backup.replace(needle, pre_fix, 1))
    return backup, path
