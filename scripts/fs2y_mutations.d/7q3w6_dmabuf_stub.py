"""Mutation for 7q3w6_dmabuf_stub (gpu-sim-7q3w.6).

Restores the PRE-FIX shape of experiments/gpu-sim-7q3w.3/ibverbs_shim.c: a dmabuf registration is taken
on trust.  The fd is never mapped, never checked to alias the iova, and any fd at all moves the counter --
which is the behaviour the bead measured (dmabuf_registrations=1 with nothing registered).

The plant must go red by TEST OUTCOME: tests/test_7q3w6_dmabuf_contract.py compiles the shim and the
contract binary and requires the line "ASSERT ok: an fd for other memory refuses, no registration
counted", so a shim that accepts any fd fails the assertion rather than failing to build.
"""
import os

MUTATIONS = {"7q3w6_dmabuf_stub":
             "7q3w.6: register any dmabuf fd without mapping or aliasing it (the pre-fix shape)"}

NEEDLE = "    uint64_t file_off = offset;"
STUB = """    /* PRE-FIX: the fd is opaque, the MR is built over the iova, any fd counts. */
    struct ibv_mr *stub_mr = mk_mr(pd, (void *)(uintptr_t)iova, iova, len, access);
    if (stub_mr) __atomic_add_fetch(&fakeib_dmabuf_registrations, 1, __ATOMIC_RELAXED);
    return stub_mr;
"""


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.3", "ibverbs_shim.c")
    backup = open(path).read()
    if backup.count(NEEDLE) != 1:
        raise RuntimeError("7q3w6_dmabuf_stub mutation did not apply: the registration path moved")
    open(path, "w").write(backup.replace(NEEDLE, STUB + NEEDLE, 1))
    return backup, path
