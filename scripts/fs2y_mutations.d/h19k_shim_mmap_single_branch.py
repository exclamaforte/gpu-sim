"""h19k: restore the duplicate mmap-fail if branch in 7q3w.3/ibverbs_shim.c.

tests/test_h19k_followups.py::test_shim_has_single_mmap_failed_branch must fail
by ASSERTION when this plant is applied.
"""
import os

MUTATIONS = {
    "h19k_shim_mmap_single_branch":
        "h19k: restore the duplicate MAP_FAILED if branch in ibverbs_shim.c",
}

NEW = '''        if (map == MAP_FAILED) {
            __atomic_store_n(&fakeib_dmabuf_last_errno, EINVAL, __ATOMIC_RELAXED);
            errno = EINVAL;
            return NULL;
        }
'''
OLD = '''        if (map == MAP_FAILED) __atomic_store_n(&fakeib_dmabuf_last_errno, EINVAL, __ATOMIC_RELAXED);
        if (map == MAP_FAILED) { errno = EINVAL; return NULL; }
'''


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.3", "ibverbs_shim.c")
    backup = open(path).read()
    if backup.count(NEW) != 1:
        raise RuntimeError("h19k_shim_mmap_single_branch: MAP_FAILED block moved")
    mutated = backup.replace(NEW, OLD, 1)
    if mutated == backup:
        raise RuntimeError("h19k_shim_mmap_single_branch: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
