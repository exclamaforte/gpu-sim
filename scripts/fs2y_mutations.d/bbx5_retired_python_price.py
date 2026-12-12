"""bbx5: restore the RETIRED ring price in the Python mirror only.

xyy1 collapsed `epic_cluster/nccl_cost.py` to `steps * (alpha + hop_s)` in both
regimes.  bch9's Pareto table and elq2's base_winner were priced through THIS
mirror, so the successor record (experiments/gpu-sim-bbx5/metrics.json) lands
only if the mirror still charges the collapsed price.

This mutation puts the pre-xyy1 branch back -- one alpha when a hop's transfer
outlasts it -- and touches NO C code, which is the point of bbx5: the defect
that moved a landed decision reached it only through the Python door.

tests/test_bbx5.py::TestBbx5Record::test_the_record_regenerates_byte_identically
must FAIL BY ASSERTION (the regenerated record differs from the committed one,
or verify's collapsed-price check refuses), not by an import error.
"""
MUTATIONS = {
    "bbx5_retired_python_price":
        "bbx5: the Python mirror prices one hop again, so the successor record no longer reproduces",
}


def apply(root):
    import os
    path = os.path.join(root, "epic_cluster", "nccl_cost.py")
    backup = open(path).read()
    old = "    total = steps * (alpha + hop_s)\n    lat = steps * alpha\n"
    new = ("    if hop_s > alpha:  # bbx5: the RETIRED one-hop price\n"
           "        total = alpha + steps * hop_s\n"
           "        lat = alpha\n"
           "    else:\n"
           "        total = steps * (alpha + hop_s)\n"
           "        lat = steps * alpha\n")
    if old not in backup:
        raise RuntimeError("bbx5 mutation did not apply: the collapsed ring price is not in "
                           "epic_cluster/nccl_cost.py (the mirror moved; re-point the mutation)")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("bbx5 mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
