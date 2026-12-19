"""gpu-sim-umk4: restore the stale 7q3w.6 NOT_DEMONSTRATED wording.

tests/test_umk4_stale_record_wording.py::test_7q3w6_not_demonstrated_record_regenerates_with_corrected_wording
must fail by ASSERTION when this plant is applied.
"""
import os

MUTATIONS = {
    "umk4_7q3w6_not_demonstrated_rewrite":
        "umk4: restore stale NOT EXERCISED dmabuf wording in 7q3w.6 gen_metrics.py",
}

NEW = (
    "    \"THAT REAL NCCL USES IT. The 7q3w.3 arm's dmabuf evidence is PROBE ONLY: its capability probe \"\n"
    "    \"calls ibv_reg_dmabuf_mr with its own deliberately invalid fd (-1), and the driver was not asked \"\n"
)
OLD = (
    "    \"THAT REAL NCCL USES IT. NCCL loads the driver API through cudaGetDriverEntryPointByVersion on the \"\n"
    "    \"RUNTIME, and our runtime does not implement cudaGetDriverEntryPoint*, so NCCL's export/registration \"\n"
)


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.6", "gen_metrics.py")
    backup = open(path).read()
    if backup.count(NEW) != 1:
        raise RuntimeError("umk4_7q3w6_not_demonstrated_rewrite: NOT_DEMONSTRATED moved")
    mutated = backup.replace(NEW, OLD, 1)
    if mutated == backup:
        raise RuntimeError("umk4_7q3w6_not_demonstrated_rewrite: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
