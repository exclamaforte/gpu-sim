"""shard: y9or_load_invariance

Breaks the record's headline consistency: metrics.json's `modelled_s` no longer
equals the enforced_s the ten committed runs report -- the shape a hand-edited or
non-recomputed record takes (the FINDING quoting a number the runs do not show).
"""
MUTATIONS = {"y9or_load_invariance": "record headline modelled_s no longer equals the runs (gpu-sim-y9or)"}


def apply(root):
    """Change the headline modelled_s; the bound test must notice."""
    import os
    path = os.path.join(root, "experiments", "gpu-sim-y9or", "metrics.json")
    backup = open(path).read()
    mutated = backup.replace('"modelled_s": 0.00183533', '"modelled_s": 0.00183503', 1)
    assert mutated != backup, "the headline field was not found: the record changed shape"
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
