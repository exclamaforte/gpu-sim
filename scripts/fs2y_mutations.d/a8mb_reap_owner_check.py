MUTATIONS = {"a8mb_reap_owner_check": "a8mb: the sweep ignores the maps scan, so a LIVE segment can be unlinked underneath its owner"}

def apply(root):
    """Drop the ownership signal the bead exists for: a segment is reclaimed even while a process maps it.

    Bound test: tests/test_a8mb_devshm_reap.py::ReapTest::test_a_mapped_segment_is_never_reclaimed -- with no
    owner check every old segment is a candidate, which is the blanket rm the bead explicitly rejects.
    """
    import os
    path = os.path.join(root, "scripts", "reap_devshm.py")
    text = open(path).read()
    old = """        if mapped:
            rec["reason"] = "mapped by pid(s) %s" % ",".join(map(str, mapped))
            out["kept"].append(rec)"""
    if old not in text:
        raise RuntimeError("a8mb_reap_owner_check: anchor not found")
    new = """        if False:  # MUTATED: the owner check is skipped
            rec["reason"] = "mapped by pid(s) %s" % ",".join(map(str, mapped))
            out["kept"].append(rec)"""
    open(path, "w").write(text.replace(old, new, 1))
    return text, path
