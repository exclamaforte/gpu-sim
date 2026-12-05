"""Mutation for 9jpn_record_handwritten (gpu-sim-9jpn).

The pre-fix shape: a record that is not what its generator produces -- here the generator drops the arms, so
the committed record and the regenerated one differ.  Red by ASSERTION (the test compares bytes), not by a
parse error.
"""
import os

MUTATIONS = {"9jpn_record_handwritten":
             "9jpn: the committed record is not what its generator produces (a hand-written claim)"}


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-9jpn", "gen_metrics.py")
    backup = open(path).read()
    if backup.count('  "arms": {') != 1:
        raise RuntimeError("9jpn_record_handwritten: the record's arms block moved")
    open(path, "w").write(backup.replace('  "arms": {', '  "arms_DROPPED": {', 1))
    return backup, path
