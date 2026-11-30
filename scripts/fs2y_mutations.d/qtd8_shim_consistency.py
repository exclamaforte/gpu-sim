"""Reintroduce the qtd8 defect as a plant: the first published bus becomes unresolvable.

The shim publishes every modelled device's bus and must resolve each one back.  Starting the
reverse lookup at device 1 leaves the FIRST device's published bus refused -- exactly the class
of contradiction the bead measured (bus published, then refused with an error) -- while every
other device still resolves, so a test that merely "calls the function and gets CUDA_SUCCESS
somewhere" would stay green.

(gpu-sim-s2vc rebase: the lookup was rewritten to walk the view and to accept the domain-less
spelling, so the needle is the loop's start, not the old range check.)
"""
MUTATIONS = {"qtd8_shim_consistency": "the reverse PCI lookup accepts exactly what the shim publishes (gpu-sim-qtd8)"}


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.4", "shim", "vdev.c")
    backup = open(path).read()
    needle = "for (int i = 0; i < vdev_view_count(); i++) {\n        char buf[64], shortbuf[64];"
    if needle not in backup:
        raise RuntimeError("qtd8 mutation did not apply: the reverse lookup loop moved")
    mutated = backup.replace(
        needle,
        "for (int i = 1; i < vdev_view_count(); i++) {  /* mutation: skip device 0 */\n"
        "        char buf[64], shortbuf[64];", 1)
    if mutated == backup:
        raise RuntimeError("qtd8 mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
