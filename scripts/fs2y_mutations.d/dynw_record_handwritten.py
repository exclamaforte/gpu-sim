"""Mutation for dynw_record_handwritten (gpu-sim-dynw).

The pre-fix shape: a record that is not what its generator produces -- here the
generator renames the arm table, so the committed record and the regenerated one
differ.  Red by ASSERTION (the bound test compares bytes), not by a parse error.
"""
import os

MUTATIONS = {"dynw_record_handwritten":
             "dynw: the record drifts from its generator (a hand-written claim)"}


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-dynw", "gen_metrics.py")
    backup = open(path).read()
    if backup.count('        "arms": {') != 1:
        raise RuntimeError("dynw_record_handwritten: the record's arms block moved")
    open(path, "w").write(backup.replace('        "arms": {', '        "arms_DROPPED": {', 1))
    return backup, path
