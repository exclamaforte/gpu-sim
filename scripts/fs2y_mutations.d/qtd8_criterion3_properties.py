"""Forward the host card's PCI bus again; criterion 3's test must fail BY ASSERTION.

The identity attributes are the part of "the properties describe the modelled device" that the shim
still models after the s2vc merge; making the PCI_BUS_ID arm fall through to the shared forward call
hands every modelled device the real card's bus, which is the leak qtd8 exists to prevent.

THE FIRST VERSION OF THIS PLANT DID NOT COMPILE: it renamed the case label to an undefined
identifier, so the bound test died in its build step with CalledProcessError and the row was
recorded as "bit" with no assertion anywhere (reviewer-measured).  This version inserts a `break;`
-- valid C, no new identifiers -- so the test runs and the comparison fails on the values.
"""
MUTATIONS = {"qtd8_criterion3_properties": "the properties describe the modelled device, not the host card (gpu-sim-qtd8 criterion 3)"}


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.4", "shim", "vdev.c")
    backup = open(path).read()
    needle = "case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: {"
    if needle not in backup:
        raise RuntimeError("qtd8_criterion3_properties mutation did not apply: the attribute case moved")
    mutated = backup.replace(
        needle,
        needle + "\n            break;  /* MUTANT: forward the host bus, do not model it */", 1)
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
