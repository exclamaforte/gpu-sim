"""Mutation for n7tp_share_plant (gpu-sim-n7tp).

THE PLANT the bead asks for: edit the DECLARED share -- one uplink instead of two, i.e. 4:1 instead of
2:1 -- so the rate the shim charges from is no longer half the port rate.  On the device this moved the
accounted wire ratio from 1.124086 to 1.372319 (job 20261205t060953-3ec6e163); this CPU arm proves the
declaration is what the charge is a function of, and that a label change is a no-op.

The plant must go red by TEST OUTCOME: tests/test_n7tp_wire_accounting.py asserts the 2:1 spec declares
exactly half the port rate, so it fails on the changed declaration rather than on a parse error.
"""
import os

MUTATIONS = {"n7tp_share_plant":
             "n7tp: declare 4:1 instead of 2:1 across the leaf (the declared-share plant)"}

NEEDLE = "DEVICES_PER_RACK, DEVICES_PER_RACK // 2,"


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-9pa0", "specs.py")
    backup = open(path).read()
    if backup.count(NEEDLE) != 1:
        raise RuntimeError("n7tp_share_plant did not apply: the 2:1 uplink count moved")
    # the plant must change the file's BYTE LENGTH (fs2y ledger rule: a same-length edit invalidation
    # relies on a cache the restore defeats), so the replacement carries a marker comment.
    planted = "DEVICES_PER_RACK, DEVICES_PER_RACK // 4,  # PLANT n7tp: declared 4:1"
    open(path, "w").write(backup.replace(NEEDLE, planted, 1))
    return backup, path
