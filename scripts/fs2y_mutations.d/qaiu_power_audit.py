MUTATIONS = {"qaiu_power_audit": "qaiu: a scalar of the committed power audit is RETYPED, so the record no longer follows from its inputs"}


def apply(root):
    """Retype the committed paired delta, leaving every input untouched.

    That is the defect the ledger row exists for: a record that is HAND-TYPED instead of derived.
    tests/test_qaiu.py::test_analysis_reproducible regenerates the record from the six replicate
    files with analyze_power.py and compares, so it fails BY ASSERTION on this -- the committed
    record stops matching the one its own inputs produce. A corner of the check is deliberate: the
    corrupted key is the headline paired delta, which `_normalize` does NOT drop (it drops only
    `environment`), so the arm cannot pass by normalising the defect away.
    """
    import json
    import os
    path = os.path.join(root, "experiments", "gpu-sim-qaiu", "metrics.json")
    backup = open(path).read()
    record = json.loads(backup)
    block = record.get("as_landed_over_rows")
    if not isinstance(block, dict) or "paired_delta_mean" not in block:
        raise RuntimeError(
            "qaiu_power_audit mutation did not apply: as_landed_over_rows.paired_delta_mean moved "
            "(the record's shape changed; repoint this mutation rather than deleting it)")
    block["paired_delta_mean"] = 999.0
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    return backup, path
