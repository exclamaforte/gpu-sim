"""Mutation for mzs5_trunk_resolution."""
import os

MUTATIONS = {"mzs5_trunk_resolution": "mzs5: hardcode trunk to 'master'"}


def apply(root):
    path = os.path.join(root, "scripts", "safe_git_add.py")
    backup = open(path).read()
    old = "    return _resolve_trunk(str(repo))\n"
    new = "    return \"master\"\n"
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("mzs5 mutation anchor not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
