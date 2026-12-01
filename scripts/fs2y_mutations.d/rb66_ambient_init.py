MUTATIONS = {"rb66_ambient_init": "rb66 fixture: throwaway repo left on the ambient default branch"}


def apply(root):
    """Mutation for rb66_ambient_init: let the ambient init.defaultBranch choose the branch.

    This is the defect rb66 fixed, reproduced exactly: the hazard fixture must have a MASTER, and
    `git init -q` alone gives it whatever `init.defaultBranch` says (main on this machine). The old
    version of this mutation pointed init at 'main' instead, so the fixture's next `git checkout
    master` raised CalledProcessError and every test ERRORED -- a fixture exception, which certifies
    nothing (gpu-sim-d2jc / the vuoq rule).

    With this shape the row's bound test catches the CalledProcessError and asserts on it, so the
    plant fails BY ASSERTION and says which property broke.
    """
    import os
    path = os.path.join(root, "tests", "test_safe_git_add.py")
    backup = open(path).read()
    old = 'git(self.repo, "init", "-q", "-b", "master")'
    new = 'git(self.repo, "init", "-q")'
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("rb66 mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
