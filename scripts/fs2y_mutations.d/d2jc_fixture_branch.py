MUTATIONS = {"d2jc_fixture_branch": 'd2jc: the hazard fixture leans on the ambient init.defaultBranch'}


def apply(root):
    """Remove the fixture's explicit branch, so init.defaultBranch decides (the rb66 defect).

    The bound test builds the same repo under a hostile ambient config and asserts it has a
    master/side pair; with this in place it fails BY ASSERTION, naming the property
    (gpu-sim-d2jc).
    """
    import os
    path = os.path.join(root, "tests", "test_safe_git_add.py")
    backup = open(path).read()
    old = 'git(self.repo, "init", "-q", "-b", "master")'
    new = 'git(self.repo, "init", "-q")'
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("d2jc mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
