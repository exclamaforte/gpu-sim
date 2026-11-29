MUTATIONS = {"3v6d4_key_driven_schedule": "3v6d4 schedule misses the dp shards (gpu-sim-3v6d.4)"}


def apply(root):
    """Restore the WIP defect: drop the two dp shard keys from the schedule.

    With them gone the model still charges dp_reducescatter + dp_allgather for any
    zero>=2 config (exactly the 5o4.5 winner), but the schedule has no primitive for
    those keys, so the dp term measures zero bytes.  That is the defect the reviewer
    refused to submit, and it must make the product test fail by ASSERTION, naming the
    keys -- not by a collection error.
    """
    import os
    path = os.path.join(root, "scripts", "cluster_step.py")
    with open(path) as f:
        backup = f.read()
    mutated = backup.replace(
        '    "dp_reducescatter": ("reducescatter", "dp"),\n'
        '    "dp_allgather":     ("allgather", "dp"),\n', "", 1)
    if mutated == backup:
        raise AssertionError("mutation did not apply: COLLECTIVES dp keys not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
