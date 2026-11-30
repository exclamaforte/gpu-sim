MUTATIONS = {"64tp_shm_reap": "64tp stale-segment reaper disabled (gpu-sim-64tp)"}

def apply(root):
    """Mutation for 64tp_shm_reap: keep the reaper's scan but drop its unlink.

    The reaper still walks /dev/shm and still decides a segment is stale; only the removal is gone,
    which is exactly the state before gpu-sim-64tp: the leak survives a killed run.
    """
    import os
    path = os.path.join(root, "src", "fakegpu_fabric.c")
    backup = open(path).read()
    needle = "                shm_unlink(nm);   /* fd stays open: a racer's mapping survives */"
    assert needle in backup, "64tp_shm_reap: anchor missing in src/fakegpu_fabric.c"
    mutated = backup.replace(needle, "                (void)nm;   /* MUTATED: leak kept */", 1)
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
