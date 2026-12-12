"""jg22: remove the VDEV_VIEW_NODE wiring from probe_nodes.py.

This is the defect jg22 re-measured on current main: the launcher sets the
child's device node (VDEV_NODE) but not the shim's opt-in view node
(VDEV_VIEW_NODE), so the child enumerates the whole 64-device cluster and the
isolation checks cannot pass.  tests/test_jg22_vdev_view_node.py must FAIL by
ASSERTION (its own message names the missing key), not by a parse error.
"""
MUTATIONS = {
    "jg22_view_node_unwired":
        "jg22: probe_nodes.py omits VDEV_VIEW_NODE, so a child sees the whole 64-device cluster (gpu-sim-jg22/ox7m)",
}


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.4", "probe_nodes.py")
    backup = open(path).read()
    old = '            e["VDEV_VIEW_NODE"] = str(pinned)\n'
    if old not in backup:
        raise RuntimeError("jg22 mutation did not apply: the VDEV_VIEW_NODE line is not in "
                           "probe_nodes.py (the wiring moved; re-point the mutation)")
    mutated = backup.replace(old, "", 1)
    if mutated == backup:
        raise RuntimeError("jg22 mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
