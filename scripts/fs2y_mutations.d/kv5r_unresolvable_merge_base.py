MUTATIONS = {"kv5r_unresolvable_merge_base": 'the deletes-landed guard fail-opens when the merge-base cannot be resolved (gpu-sim-kv5r)'}

def apply(root):
    """Restore the fail-open: an unresolvable merge-base certifies instead of refusing.

    Measured on main: the same call printed "could not find merge-base between ..."
    and returned 0, so a hard stage certified a tree it could not measure. The mutant
    keeps the message and flips only the exit code, so the arm fails on the code it
    names, not on the message.
    """
    import os
    path = os.path.join(root, "scripts", "check_deletes_landed.py")
    backup = open(path).read()
    old = '        return 2  # kv5r: refuse to certify a tree it could not measure'
    new = '        return 0  # MUTATED: fail-open restored'
    if old not in backup:
        raise RuntimeError("kv5r_unresolvable_merge_base: the guard is not where it was")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("kv5r_unresolvable_merge_base: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
