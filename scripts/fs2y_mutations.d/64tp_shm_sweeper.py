MUTATIONS = {"64tp_shm_sweeper": "64tp sweeper counts live owners as leaks (gpu-sim-64tp)"}

def apply(root):
    """Mutation for 64tp_shm_sweeper: drop the liveness test from the leak rule.

    With this, `leaks()` returns every pid-named segment -- so a running job's segment reads as a
    leak and a preflight would delete somebody's live shared memory. The bound test must fail by
    assertion; a mutation that reports live owners is exactly the glob delete the rule forbids.
    """
    import os
    path = os.path.join(root, "scripts", "check_shm_leaks.py")
    backup = open(path).read()
    needle = '    return [e for e in entries if e["pid"] is not None and not e["alive"]]'
    assert needle in backup, "64tp_shm_sweeper: anchor missing in scripts/check_shm_leaks.py"
    mutated = backup.replace(
        needle, '    return [e for e in entries if e["pid"] is not None]  # MUTATED', 1)
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
