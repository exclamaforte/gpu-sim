MUTATIONS = {"s2vc_hardcoded_size": "s2vc: build 8 devices regardless of the spec, the shape this host happens to have"}

import os

TARGET = os.path.join("experiments", "gpu-sim-s2vc", "gen_views.py")
ANCHOR = "    for dev in range(per_node * nodes):"
HARDCODED = "    for dev in range(8):  # MUTANT: this host has 8 devices per node"


def apply(root):
    """Make the sysfs/procfs view builder produce 8 devices whatever the spec says.

    This is the defect the bead exists to rule out: a shim that "works" on this
    machine because the real card sits in an 8-device host, and is wrong about
    every other cluster.  The bound test asserts a 3x2 shape presents 6 devices, so
    it fails by ASSERTION -- not by an import error, a crash or a collection error.
    """
    path = os.path.join(root, TARGET)
    backup = open(path).read()
    if ANCHOR not in backup:
        raise RuntimeError("s2vc_hardcoded_size mutation anchor not found")
    mutated = backup.replace(ANCHOR, HARDCODED, 1)
    if mutated == backup:
        raise RuntimeError("s2vc_hardcoded_size mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
