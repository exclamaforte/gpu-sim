"""Drop the last row from the shard plan; the partition test must fail.

The defect this guards is exactly the one that produced a vacuously green stage: a row that no
shard walks is a row nobody checks, and the stage still prints "OK".  Slicing off the final name
is the smallest mutation with that shape.
"""
MUTATIONS = {"oui0_stage_sharding": "the append-only stage's shards partition the ledger's rows (gpu-sim-oui0)"}


def apply(root):
    import os
    path = os.path.join(root, "scripts", "run_append_only_stage.sh")
    backup = open(path).read()
    needle = 'print(",".join(names[i - 1::n]))'
    if needle not in backup:
        raise RuntimeError("oui0_stage_sharding mutation did not apply: the shard slice moved")
    # only the DRY-RUN plan is mutated (the walk's own slice stays correct): the test
    # reads the plan, and a plan that silently loses a row is what must not pass.
    mutated = backup.replace(needle, 'print(",".join(names[i - 1:-1:n]))', 1)
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
