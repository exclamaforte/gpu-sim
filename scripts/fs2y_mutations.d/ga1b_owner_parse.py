MUTATIONS = {"ga1b_owner_parse": "ga1b: the sweeper cannot read a segment's owner, so a dead owner's segment is never reaped"}


def apply(root):
    """Mutation for ga1b_shm_ownership: make the name parser answer "no owner" for every trailing-form name.

    That is the pre-fix behaviour in one line: a parser that cannot establish the owner calls every gpusim-*
    segment unknown, so a DEAD owner's segment is never reaped and a repo-caused leak is left on disk (measured:
    17 segments, 1.59 GiB, 0 matching the parsers' pattern). The bound arm must fail BY ASSERTION on the
    sweeper's output -- it asserts rc=1 and "LEAK <the fabric's name>", and a blind parser prints neither.

    gpu-sim-a8mb moved the parser out of check_shm_leaks.py into scripts/shm_names.py (one parser for the three
    /dev/shm tools), so the anchor moved with it. The mutation still blinds the SAME answer -- it now blinds it
    for every reader, which is what one parser means.
    """
    import os
    path = os.path.join(root, "scripts", "shm_names.py")
    backup = open(path).read()
    needle = ("    m = TRAILING_RE.search(name)\n"
              "    if not m:\n"
              "        return None\n"
              "    pid = int(m.group(1))\n"
              "    return pid if 0 < pid <= pid_max() else None")
    assert needle in backup, "ga1b_owner_parse: anchor missing in scripts/shm_names.py"
    mutated = backup.replace(needle, "    return None  # MUTATED: the name is not read at all", 1)
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
