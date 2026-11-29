"""Make the shim answer a count the model does not have; criterion 2's test must fail.

cuDeviceGetCount returning one FEWER than the view is the original defect seen from the other
side: driver and runtime no longer agree, because the shim's own enumeration stops one device
short of the model it publishes.  The bound test compares the LIVE count with the spec's modelled
count, so it fails by AssertionError.

(gpu-sim-s2vc rebase: the count is vdev_view_count(), the shape being a LAB_SPEC knob.)
"""
MUTATIONS = {"qtd8_criterion2_counts": "the shim's count is the modelled count the arms recorded (gpu-sim-qtd8 criterion 2)"}


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.4", "shim", "vdev.c")
    backup = open(path).read()
    needle = "CUresult cuDeviceGetCount(int *n) { if (!n) return CUDA_ERROR_INVALID_VALUE; *n = vdev_view_count(); return CUDA_SUCCESS; }"
    if needle not in backup:
        raise RuntimeError("qtd8_criterion2_counts mutation did not apply: cuDeviceGetCount moved")
    with open(path, "w") as f:
        f.write(backup.replace(needle, needle.replace("vdev_view_count()", "vdev_view_count() - 1"), 1))
    return backup, path
