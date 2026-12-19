"""gpu-sim-umk4: restore the stale 7q3w.5 NOT_MODELLED wording in capture.py.

tests/test_umk4_stale_record_wording.py::test_7q3w5_not_modelled_record_regenerates_deterministically
must fail by ASSERTION when this plant is applied.
"""
import os

MUTATIONS = {
    "umk4_7q3w5_not_modelled_rewrite":
        "umk4: restore stale NOT EXERCISED dmabuf wording in 7q3w.5 capture.py",
}

NEW = (
    "    \"No physical NIC or DMA, no GDR/dmabuf registration (7q3w.6; its \"\n"
    "    \"dmabuf evidence is PROBE ONLY -- a deliberately invalid fd=-1 probe, \"\n"
    "    \"the driver was not asked to export), no second GPU and therefore no \"\n"
)
OLD = (
    "    \"No physical NIC or DMA, no GDR/dmabuf registration (7q3w.6, NOT \"\n"
    "    \"EXERCISED by design), no second GPU and therefore no B300 compute \"\n"
    "    \"time (a collective's compute time is this 5090's). No 8-way \"\n"
)


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.5", "capture.py")
    backup = open(path).read()
    if backup.count(NEW) != 1:
        raise RuntimeError("umk4_7q3w5_not_modelled_rewrite: NOT_MODELLED moved")
    mutated = backup.replace(NEW, OLD, 1)
    if mutated == backup:
        raise RuntimeError("umk4_7q3w5_not_modelled_rewrite: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
