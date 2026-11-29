"""Make the shim answer a count the arms did not record; criterion 2's test must fail.

cuDeviceGetCount returning B300_NVDEV - 1 is the shape of the original defect seen from the
other side: the driver and the runtime no longer agree, because the shim's own enumeration stops
one device short of the model it publishes.  The bound test compares the LIVE count against the
count recorded in arms/C-vdev-our-runtime.json, so it fails by AssertionError.
"""
MUTATIONS = {"qtd8_criterion2_counts": "the shim's count is the modelled count the arms recorded (gpu-sim-qtd8 criterion 2)"}


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.4", "shim", "vdev.c")
    backup = open(path).read()
    needle = "CUresult cuDeviceGetCount(int *n) { if (!n) return CUDA_ERROR_INVALID_VALUE; *n = B300_NVDEV; return CUDA_SUCCESS; }"
    if needle not in backup:
        raise RuntimeError("qtd8_criterion2_counts mutation did not apply: cuDeviceGetCount moved")
    with open(path, "w") as f:
        f.write(backup.replace(needle, needle.replace("B300_NVDEV;", "B300_NVDEV - 1;"), 1))
    return backup, path
