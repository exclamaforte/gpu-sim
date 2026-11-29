"""Revert the fix: stop calling fg_fab_links_init in the plugin.

That is exactly the defect gpu-sim-hqxw measured -- with a topology supplied, every per-link
transfer is rejected with EINVAL because the fabric's n_links is 0 -- so the bound end-to-end test
must fail by AssertionError.  The test rebuilds the plugin itself, so no make is needed here.
"""
MUTATIONS = {"hqxw_link_table": "the plugin installs the fabric link table its topology describes (gpu-sim-hqxw)"}


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-m3d.8", "src", "ncclnetsim_fabric.c")
    backup = open(path).read()
    needle = "int lrc = fg_fab_links_init(FAB, nlinks > 0 ? nlinks : 1);"
    if needle not in backup:
        raise RuntimeError("hqxw_link_table mutation did not apply: the init call moved")
    mutated = backup.replace(needle, "int lrc = FG_FAB_OK; (void)nlinks; /* mutation: no link table */", 1)
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
