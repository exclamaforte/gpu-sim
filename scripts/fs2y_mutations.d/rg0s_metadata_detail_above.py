"""rg0s: revert the metadata-detail pointer from "below" back to "above".

Bound test: tests/test_rg0s_followups.py::test_metadata_detail_wording_says_below
(and tests/test_ebmg_gpu_preflight.py's behavioral assertion) fail by assertion
when the unreadable-metadata refusal points above lines printed below it.

The replacement is longer, changing the target's byte length (gpu-sim-96uk).
"""
import os

MUTATIONS = {
    "rg0s_metadata_detail_above":
        "rg0s: gpu_run unreadable-metadata refusal points at the metadata detail above again",
}


def apply(root):
    path = os.path.join(root, "scripts", "gpu_run.sh")
    backup = open(path).read()
    good = "see the metadata detail below."
    bad = "see the metadata detail printed above."
    if backup.count(good) != 1:
        raise RuntimeError("rg0s_metadata_detail_above: corrected wording not found")
    mutated = backup.replace(good, bad, 1)
    if mutated == backup or len(mutated.encode()) == len(backup.encode()):
        raise RuntimeError("rg0s_metadata_detail_above: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
