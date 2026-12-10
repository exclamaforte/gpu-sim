MUTATIONS = {"cy5q_alpha_drift": "cy5q: shift absolute_s by 4e-11 s (alpha +2e-5 us) while the record states 5 us (gpu-sim-cy5q)"}


def apply(root):
    """The artifact's absolute_s moves by 4e-11 s (alpha +2e-5 us, a 4e-6 relative
    move); the record still states 5 us.

    This is the failure mode gpu-sim-cy5q exists for: the doubling arm used to
    hardcode lat = 5e-6, so a table regenerated at a different hop latency would
    recompute with the OLD alpha and could pass while the record and the artifact
    drifted together.  The pin now recovers alpha from the artifact and asserts it
    equals the latency FINDING states, so under this mutation the doubling arm
    must fail and the other arms must keep passing:

      * absolute_s = ... + 2*lat, so a latency move of d seconds shifts every
        absolute_s by 2d; the adapter also carries delta_pct = 100*absolute_rel,
        which is derived and must move with it;
      * 2d = 4e-11 s (d = 2e-5 us, i.e. a 4e-6 relative move in alpha) is small
        enough that the table still prints the same cells -- 9 decimals on the
        absolute column, 1 significant digit on rel, 5 on delta -- so the
        table-vs-artifact arm keeps matching and the plant isolates the
        record-vs-artifact check rather than re-testing the table;
      * the relative move is 4e-6 against the pin's 1e-6 tolerance, so it cannot
        be mistaken for float noise.
    """
    import json
    import os
    path = os.path.join(root, "experiments", "gpu-sim-gj6k", "metrics.json")
    backup = open(path).read()
    doc = json.loads(backup)
    delta = 4.0e-11
    for row in doc["rows"]:
        row["absolute_s"] = row["absolute_s"] + delta
        row["absolute_rel"] = abs(row["enforced_s"] - row["absolute_s"]) / row["absolute_s"]
        row["delta_pct"] = 100.0 * row["absolute_rel"]
    mutated = json.dumps(doc, indent=1) + "\n"
    if mutated == backup:
        raise RuntimeError("cy5q_alpha_drift: the artifact's absolute_s did not move")
    if len(mutated.encode()) == len(backup.encode()):
        raise RuntimeError("cy5q_alpha_drift: the mutation did not change the "
                           "target's byte length (gpu-sim-96uk)")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
