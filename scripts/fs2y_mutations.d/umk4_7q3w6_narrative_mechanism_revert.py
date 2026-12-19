"""gpu-sim-umk4: revert the 7q3w.6 NARRATIVE to the wrong runtime entry-point story.

tests/test_umk4_stale_record_wording.py::test_7q3w6_not_demonstrated_record_regenerates_with_corrected_wording
must fail by ASSERTION when this plant is applied.

The replacement changes the target's byte length (gpu-sim-96uk).
"""
import os

MUTATIONS = {
    "umk4_7q3w6_narrative_mechanism_revert":
        "umk4: restore the stale NCCL runtime-entry-point NARRATIVE in 7q3w.6 gen_metrics.py",
}

NEW = '''    "or for an fd naming other memory. NCCL-level registration is still not reached: NCCL embeds "
    "static cudart, so its driver entry points are resolved inside libnccl, not on our runtime; "
    "the pinned wheel's embedded cudart refuses the fake driver module after the export tables are "
    "served ('integrity checks failed', cudaErrorSoftwareValidityNotEstablished 103), making the "
    "NCCL-level arm UNMET-WITH-CAUSE on the pinned wheel."
'''

OLD = '''    "or for an fd naming other memory. NCCL-level registration is still not reached: NCCL 2.32 "
    "loads every driver symbol through cudaGetDriverEntryPointByVersion from the RUNTIME, which the "
    "model's fake runtime does not implement, so the arm's NCCL gets the real driver's functions."
'''


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.6", "gen_metrics.py")
    backup = open(path).read()
    if backup.count(NEW) != 1:
        raise RuntimeError("umk4_7q3w6_narrative_mechanism_revert: corrected NARRATIVE block not found")
    mutated = backup.replace(NEW, OLD, 1)
    if mutated == backup or len(mutated.encode()) == len(backup.encode()):
        raise RuntimeError(
            "umk4_7q3w6_narrative_mechanism_revert: mutation changed nothing or kept byte length")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
