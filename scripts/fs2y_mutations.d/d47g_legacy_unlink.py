MUTATIONS = {"d47g_legacy_unlink": "the legacy unsuffixed /gpusim-<run_id> segment is never unlinked, so a shim that predates the owner-pid suffix leaks ~604 MB per sample (gpu-sim-d47g)"}


def apply(root):
    """Skip the d47g legacy unlink: one condition wide, exactly the leak the fix removes.

    fg_fab_unlink() is what a CURRENT library runs; the stale shim that created the
    segment is gone.  Dropping the `if (!fg_trailing_pid(...))` arm reproduces the
    measured poisoning (a create under /gpusim-<rid>, an unlink of /gpusim-<rid>-<ppid>,
    604 MB per sample until /dev/shm fills with SIGBUS) while leaving the suffixed
    unlink, ENOENT handling and shm_name() untouched -- so only the arm that pins the
    legacy spelling may red.
    """
    import os
    path = os.path.join(root, "src", "fakegpu_fabric.c")
    backup = open(path).read()
    old = "    if (!fg_trailing_pid(run_id, &in_id)) {"
    new = "    if (0) {  /* MUTATED: the legacy unsuffixed name is not reclaimed */"
    if old not in backup:
        raise RuntimeError("d47g_legacy_unlink: the legacy-unlink condition is not where it was")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("d47g_legacy_unlink: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
