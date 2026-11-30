MUTATIONS = {"en2g_content_freshness": "en2g: freshness by mtime again: a land's identical rewrite reads stale, the gate refuses"}


def apply(root):
    """Make freshness mtime-only again: skip the content comparison entirely.

    gpu-sim-en2g measured what that costs: a land merges the branch (writing sources with the bytes
    they already had), the library is "older" by mtime, the hard stage refuses, and the failed land
    rewrites the tree so MAIN is stale for every later land. With the content path skipped the
    identical-rewrite test must fail BY ASSERTION -- a run that merely fails to happen certifies
    nothing.
    """
    import os
    path = os.path.join(root, "scripts", "check_libfakegpu_fresh.py")
    backup = open(path).read()
    needle = "    want = _srcs_sha(srcs)"
    if needle not in backup:
        raise RuntimeError("en2g_content_freshness mutation did not apply: the content check moved")
    with open(path, "w") as f:
        f.write(backup.replace(needle, "    return True, \"fresh\"  # PRE-FIX: mtime ignored, content never asked", 1))
    return backup, path
