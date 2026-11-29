"""Reintroduce the m3q6 disagreement: the base side reads the ledger RECURSIVELY.

The head side lists tests/fs2y_ledger.d flat (os.listdir); `git ls-tree -r` is recursive, so
with the row filter loosened an archived row under retired/<name>/ is visible to the base side
and invisible to the head side, and the walk reports it LOST in a tree where nothing was lost.
That is exactly what cvr5 step 3 hit with als2_fixture_shape.
"""
MUTATIONS = {"m3q6_ledger_recursion": "m3q6 ledger recursion: both readers enumerate the ledger the same way (gpu-sim-m3q6)"}


def apply(root):
    import os
    path = os.path.join(root, "scripts", "check_append_only.py")
    backup = open(path).read()
    needle = '''    parts = path.split("/")
    return (len(parts) == 3 and parts[0] == "tests" and parts[1] == "fs2y_ledger.d"
            and parts[2].endswith(".json"))'''
    if needle not in backup:
        raise RuntimeError("m3q6 mutation did not apply: the row-path rule moved")
    mutated = backup.replace(needle, '    return path.endswith(".json")   # mutation: recursive',
                             1)
    if mutated == backup:
        raise RuntimeError("m3q6 mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
