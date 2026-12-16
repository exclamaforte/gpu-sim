"""f9fa mutation: the test's git probe inherits the caller's GIT_CEILING_DIRECTORIES.

Restores the pre-f9fa helper shape (`env=env`, so None inherits os.environ). Under the
excluding ceiling the new arm installs, `_git(inside, "show", "main:...")` then resolves
to "not a git repository" (rc 128) and the arm fails on its assertion instead of
treating the caller's ceiling as a product failure.
"""
import os

MUTATIONS = {
    "f9fa_git_ceiling":
        "f9fa: the test's git probe inherits the caller's GIT_CEILING_DIRECTORIES"
}


def apply(root):
    path = os.path.join(root, "tests", "test_89mu_tmpdir_isolation.py")
    backup = open(path).read()
    old = "env=_clean_env() if env is None else env"
    new = "env=env"
    assert backup.count(old) == 1, ("f9fa plant site count", backup.count(old))
    with open(path, "w") as f:
        f.write(backup.replace(old, new, 1))
    return backup, path
