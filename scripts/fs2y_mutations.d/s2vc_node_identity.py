MUTATIONS = {"s2vc_node_identity": "s2vc: PCI_BUS_ID answers the flat base+device again, so every rank reports node 0's bus (the measured blocker-3 defect)"}

import os

TARGET = os.path.join("experiments", "gpu-sim-7q3w.4", "shim", "vdev.c")
ANCHOR = ("            *value = (int)(B300_PCI_BUS_BASE\n"
          "                           + VDEV_NODE_OF(vdev_global((unsigned)dev)) * B300_PCI_BUS_NODE_STRIDE\n"
          "                           + VDEV_LOCAL_OF(vdev_global((unsigned)dev)));")
MUTATED = ("            *value = (int)(B300_PCI_BUS_BASE + (unsigned)dev);  "
           "/* MUTANT: flat base+device, node 0's bus in every rank */")


def apply(root):
    """Restore the defect the reviewer measured in a real 8-rank run.

    child-1.log carried VDEV_PROPS dev=0 pciBusID=11 (node 0's bus) next to
    VDEV_NVML_PCIINFO idx=0 -> 00000000:2B:00.0, i.e. the runtime's PCI_BUS_ID
    attribute answered with the flat formula while the bus-id string was
    view-aware.  The bound test asks both surfaces per node, so it fails by
    ASSERTION (attribute 0x0b where the node's bus is 0x2b) -- the same sentence
    the run's own assertion prints -- not by an import or collection error.
    """
    path = os.path.join(root, TARGET)
    backup = open(path).read()
    if ANCHOR not in backup:
        raise RuntimeError("s2vc_node_identity mutation anchor not found")
    mutated = backup.replace(ANCHOR, MUTATED, 1)
    if mutated == backup:
        raise RuntimeError("s2vc_node_identity mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
