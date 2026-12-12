"""y1e0: make the reproducer take the SAFE cleanup shape the harness fix adopted.

The defect is `rmtree(Path(suite_tmpdir).parent)` -- the parent IS the configured
scratch root, so a bystander gate's sandbox dies with it. The harness fix (the
other lab's port) removes only the mkdtemp CHILD. This mutation applies exactly
that safe edit to the reproducer, so a live gate survives and the watcher sees
no identity change.

tests/test_y1e0_gate_root_cleanup.py must then FAIL BY ASSERTION (the
reproducer exits 1), because a reproducer that no longer reproduces the defect
is not evidence.
"""
MUTATIONS = {
    "y1e0_safe_cleanup":
        "y1e0: the reproducer removes its own mkdtemp child, so a live gate survives (the safe shape)",
}

OLD = "    shutil.rmtree(str(Path(suite_tmpdir).parent), True)   # removes ROOT, not its child\n"
NEW = "    shutil.rmtree(str(suite_tmpdir), True)   # y1e0: the SAFE shape (child only)\n"


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-y1e0", "reproduce_foreign_land.py")
    backup = open(path).read()
    if OLD not in backup:
        raise RuntimeError("y1e0 mutation did not apply: the reproducing rmtree line is gone "
                           "(the reproducer moved; re-point the mutation)")
    mutated = backup.replace(OLD, NEW, 1)
    if mutated == backup:
        raise RuntimeError("y1e0 mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
