"""Report the host card's SM count through the modelled device; criterion 3's test must fail.

The modelled B300 has 160 SMs and the host's RTX 5090 has 170, so answering with the host's
number is exactly "the properties no longer describe the modelled device" -- and it is the kind
of drift a shim acquires when someone wires an attribute through to the real driver.
"""
MUTATIONS = {"qtd8_criterion3_properties": "the properties describe the modelled device, not the host card (gpu-sim-qtd8 criterion 3)"}


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.4", "shim", "vdev.c")
    backup = open(path).read()
    needle = "case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *value = B300_SM_COUNT; return CUDA_SUCCESS;"
    if needle not in backup:
        raise RuntimeError("qtd8_criterion3_properties mutation did not apply: the attribute case moved")
    with open(path, "w") as f:
        f.write(backup.replace(needle, needle.replace("B300_SM_COUNT", "B300_SM_COUNT + 10"), 1))
    return backup, path
