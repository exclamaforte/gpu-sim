MUTATIONS = {"hkkh_legacy_excess_drift": "hkkh: legacy_latency_charges 602 -> 1602 in the committed record (a +1000-charge drift)"}


def apply(root):
    """The record's legacy charge count moves by +1000 (602 -> 1602).

    gpu-sim-hkkh's verdict rests on WHICH model pays the 602 packet charges: the
    legacy table model does, the enforcement does not.  A record whose charge
    count drifts away from 2*(n-1)*ceil((n-1)/n*S/1MiB) = 602 while its prose
    still claims the legacy/exempt split would let a later reader cite a number
    nobody derives any more -- exactly the drift this bead was re-opened for.

    The plant edits the artifact, not the test: the pin re-derives the count from
    the record's regime parameters, so
    test_legacy_charges_are_the_derived_packet_count must fail while the other
    arms (which do not read that field) keep passing.
    """
    import json
    import os
    path = os.path.join(root, "experiments", "gpu-sim-hkkh", "metrics.json")
    backup = open(path).read()
    doc = json.loads(backup)
    doc["legacy_latency_charges"] = 1602
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=2, sort_keys=True)
    return backup, path
