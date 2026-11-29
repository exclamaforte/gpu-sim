"""Reintroduce the qtd8 defect as a plant: an off-by-one in the accepted bus range.

The shim publishes devices 0..N-1 as buses BASE..BASE+N-1.  Changing the lower bound from
`>=` to `>` makes the FIRST device's published bus unresolvable -- exactly the class of
contradiction the bead measured (bus published, then refused with
CUDA_ERROR_INVALID_DEVICE) -- while every other device still resolves, so a test that
merely "calls the function and gets CUDA_SUCCESS somewhere" would stay green.
"""
MUTATIONS = {"qtd8_shim_consistency": "the reverse PCI lookup accepts exactly what the shim publishes (gpu-sim-qtd8)"}


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.4", "shim", "vdev.c")
    backup = open(path).read()
    needle = "bus >= VDEV_BUS_BASE &&"
    if needle not in backup:
        raise RuntimeError("qtd8 mutation did not apply: the range check moved")
    mutated = backup.replace(needle, "bus > VDEV_BUS_BASE &&", 1)
    if mutated == backup:
        raise RuntimeError("qtd8 mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
