"""Drop the last row from the shard plan; the partition test must fail.

The defect this guards is exactly the one that produced a vacuously green stage: a row that no shard walks
is a row nobody checks, and the stage still prints "OK". Slicing off the final name is the smallest mutation
with that shape.

RE-AIMED (review of gpu-sim-oui0): this mutation used to search for the inline stride slice inside
run_append_only_stage.sh. The bead's own N1 fix moved that expression into
scripts/append_only_shard_rows.py, so the needle went stale and the walk reported

    FAIL: ledger row 'oui0_stage_sharding': mutation 'oui0_stage_sharding' did not apply: the shard slice moved

-- a refusal that looks principled and certifies NOTHING, which is the ueel class exactly (and the second time
tonight a plant pointed at text its own rework had moved). The needle is now the function the stage CALLS, and
the miss is still loud.
"""
MUTATIONS = {"oui0_stage_sharding": "the append-only stage's shards partition the ledger's rows (gpu-sim-oui0)"}


def apply(root):
    import os
    path = os.path.join(root, "scripts", "append_only_shard_rows.py")
    backup = open(path).read()
    needle = "    return list(names)[i - 1::n]"
    if needle not in backup:
        raise RuntimeError("oui0_stage_sharding mutation did not apply: the shard slice moved out of "
                           "scripts/append_only_shard_rows.py (the stage's only partition expression)")
    # drop the FINAL row from every shard, so the union of the shards no longer covers the ledger: the
    # partition test must fail BY ASSERTION, not by a crash.
    mutated = backup.replace(needle, "    return list(names)[i - 1:-1:n]", 1)
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
