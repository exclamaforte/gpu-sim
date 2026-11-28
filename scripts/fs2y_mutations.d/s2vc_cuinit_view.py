MUTATIONS = {"s2vc_cuinit_view": "s2vc: cuInit returns the real driver's refusing rc again, so the modelled cluster is refused although the view has devices"}

import os

TARGET = os.path.join("experiments", "gpu-sim-7q3w.4", "shim", "vdev.c")
ANCHOR = "    return vdev_view_count() ? CUDA_SUCCESS : CUDA_ERROR_NO_DEVICE;"
MUTATED = ("    return CUDA_ERROR_NO_DEVICE;  /* MUTANT: the real driver's verdict wins, "
           "which is the refusal this bead measured */")


def apply(root):
    """Restore the defect: the process is refused although the view has devices.

    This is the measured failure, not a contrived one -- inside the namespace the
    real driver answers 100 while cuDeviceGetCount answers the spec's count, and
    torch refuses the whole cluster on that rc.  The bound test compiles vdev.c
    against a stub driver that answers 100, so it fails by ASSERTION (cuInit
    returned 100, expected 0) rather than by an import or collection error.
    """
    path = os.path.join(root, TARGET)
    backup = open(path).read()
    if ANCHOR not in backup:
        raise RuntimeError("s2vc_cuinit_view mutation anchor not found")
    mutated = backup.replace(ANCHOR, MUTATED, 1)
    if mutated == backup:
        raise RuntimeError("s2vc_cuinit_view mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
