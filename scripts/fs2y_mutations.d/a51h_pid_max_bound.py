MUTATIONS = {"a51h_pid_max_bound": "the fabric accepts any trailing number that fits 0x7fffffff as an owner pid, so a numeric hex run-id tail names a live unrelated process and a LIVE segment is read as dead (gpu-sim-a51h)"}


def apply(root):
    """Revert the bound to INT_MAX: one condition wide, exactly the hazard the fix removes.

    fg_trailing_pid() then accepts a tail above /proc/sys/kernel/pid_max, shm_name() treats the run
    id as already-owned and formats /gpusim-<rid> with NO owner, and both reapers read the tail as
    a pid -- the measured producer shape (hqxw: uuid4().hex[:10], all digits in 0.91% of runs).
    Only the arm that asks the fabric for a name above the bound may red; the verbatim-pid arm, the
    parsers and the ga1b/p3cu files are untouched.
    """
    import os
    path = os.path.join(root, "src", "fakegpu_fabric.c")
    backup = open(path).read()
    old = "    if (errno != 0 || v <= 0 || v > (long)fg_pid_max()) return 0;"
    new = "    if (errno != 0 || v <= 0 || v > 0x7fffffffL) return 0;  /* MUTATED: unbounded */"
    if old not in backup:
        raise RuntimeError("a51h_pid_max_bound: the bounded comparison is not where it was")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("a51h_pid_max_bound: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
