"""har3 plant: the classifier keys on the COMMIT a worktree has, not on a branch name.

Restores the pre-har3 line (`ref = branch`), which is the blindness verbatim: every
`git worktree add --detach` scratch tree has an empty `branch` field, so it was filed
diverged_* = KEEP and could never be counted as removable. If the bound arm stays green
under this plant the row proves nothing.
"""
MUTATIONS = {"har3_detached_classifier":
             "a detached worktree is classified by its COMMIT, not by a branch name "
             "(gpu-sim-har3)"}


def apply(root):
    import os
    path = os.path.join(root, "scripts", "check_worktree_hygiene.py")
    backup = open(path).read()
    old = "        ref = branch or head"
    new = "        ref = branch"
    assert backup.count(old) == 1, ("plant site count", backup.count(old))
    with open(path, "w") as f:
        f.write(backup.replace(old, new, 1))
    return backup, path
