"""Stop modelling the PCI bus attribute; criterion 3's test must fail.

The identity attributes are the part of "the properties describe the modelled device" that the
shim still models after the s2vc merge; removing the PCI_BUS_ID case forwards the real card's bus
for every modelled device, which is the leak qtd8 exists to prevent.
"""
MUTATIONS = {"qtd8_criterion3_properties": "the properties describe the modelled device, not the host card (gpu-sim-qtd8 criterion 3)"}


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.4", "shim", "vdev.c")
    backup = open(path).read()
    needle = "case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: {"
    if needle not in backup:
        raise RuntimeError("qtd8_criterion3_properties mutation did not apply: the attribute case moved")
    with open(path, "w") as f:
        f.write(backup.replace(needle, "case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID_MUTATION_OFF: {", 1))
    return backup, path
