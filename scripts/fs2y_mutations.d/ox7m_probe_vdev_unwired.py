"""ox7m: remove the VDEV_VIEW_NODE wiring from probe_vdev.py (A1).

s2vc made the per-node view OPT-IN, so without this line the A1 child
enumerates all 64 devices and five checks fail -- the defect ox7m fixes.  The
bound test (tests/test_ox7m_vdev_view_wiring.py, ledger row
ox7m_vdev_view_wiring) must fail by ASSERTION on the missing line, not by a
parse error.
"""
MUTATIONS = {
    "ox7m_probe_vdev_unwired":
        "ox7m: probe_vdev.py omits VDEV_VIEW_NODE, so A1's child sees all 64 devices again",
}

LINE = '    env["VDEV_VIEW_NODE"] = str(args.node)\n'


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.4", "probe_vdev.py")
    backup = open(path).read()
    if LINE not in backup:
        raise RuntimeError("ox7m mutation did not apply: probe_vdev.py no longer has the "
                           "VDEV_VIEW_NODE line (the wiring moved; re-point the mutation)")
    mutated = backup.replace(LINE, "", 1)
    if mutated == backup:
        raise RuntimeError("ox7m mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
