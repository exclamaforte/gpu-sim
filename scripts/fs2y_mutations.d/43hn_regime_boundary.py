"""Make one cell of the contention table look contended; the regime test must fail.

The bead's claim is "the NCCL path is single-collective, so no cell contends".  A plant that
turns one cell's delta from 0 to 9% is exactly the case where that claim would be false, so the
bound test (which asserts the grid AND the worst cell) must fail by AssertionError.
"""
MUTATIONS = {"43hn_regime_boundary": "the committed contention table is the grid the regime claim is about (gpu-sim-43hn)"}


def apply(root):
    import json
    import os
    path = os.path.join(root, "experiments", "gpu-sim-43hn", "contention_table.json")
    backup = open(path).read()
    doc = json.loads(backup)
    doc["rows"][0]["sample_delta_pct"] = 9.0
    with open(path, "w") as f:
        json.dump(doc, f, indent=2)
    return backup, path
