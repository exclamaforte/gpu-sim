MUTATIONS = {"ffcc_shim_enumeration": "ffcc: hardcode the shim list instead of reading `make all`"}

"""Mutation for ffcc_shim_enumeration: put back the defect the bead removes.

gpu-sim-ffcc's guard reads the preload shims from make's database (`all:`), which is what makes a NEW
shim fail without editing the checker. The old, defective shape was a hardcoded single library: the
build ships three, so two could be stale and pass. This mutation restores exactly that shape, and
tests/test_ffcc_shim_freshness.py::...test_new_shim_in_all_with_no_build_fails must go red -- it adds
a shim the checker never names and asserts the checker FAILS it, which a list cannot do.
"""
import os


def apply(root):
    path = os.path.join(root, "scripts", "check_libfakegpu_fresh.py")
    with open(path) as f:
        backup = f.read()
    anchor = ("    for source in (_shims_from_make_db(makefile), "
              "_shims_from_makefile_text(makefile)):\n")
    if anchor not in backup:
        raise RuntimeError("ffcc mutation anchor not found (shims_from_make changed shape)")
    mutated = backup.replace(
        anchor, "    for source in ([LIB],):  # MUTATION: the hardcoded single library\n", 1)
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
