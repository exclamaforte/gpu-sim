MUTATIONS = {"en2g_content_freshness": "en2g: freshness by mtime again: a land's identical rewrite reads stale, the gate refuses"}


def apply(root):
    """Put the mtime question back in front of the content one.

    gpu-sim-en2g measured what that costs: a land merges the branch (writing sources with the bytes they
    already had), mtime says "out of date", the hard stage refuses, and the failed land rewrites the tree
    so MAIN is stale for every later land. With mtime in front, the identical-rewrite test must fail BY
    ASSERTION (it asserts "fresh" for exactly that rewrite) -- a run that merely fails to happen
    certifies nothing.
    """
    import os
    path = os.path.join(root, "scripts", "check_libfakegpu_fresh.py")
    backup = open(path).read()
    needle = "    want = _srcs_sha(srcs)"
    if needle not in backup:
        raise RuntimeError("en2g_content_freshness mutation did not apply: the content check moved")
    pre_fix = (
        "    so_mtime = os.path.getmtime(so_path)\n"
        "    newer = [s for s in srcs if os.path.getmtime(s) > so_mtime]\n"
        "    if newer:\n"
        "        return False, '%s is stale by mtime (PRE-FIX): newer sources %s' % (so_path, ', '.join(newer))\n"
    ) + needle
    with open(path, "w") as f:
        f.write(backup.replace(needle, pre_fix, 1))
    return backup, path
