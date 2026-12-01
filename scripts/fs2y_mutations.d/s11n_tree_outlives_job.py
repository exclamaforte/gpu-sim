"""Remove the refusal that keeps a tree alive until its jobs are terminal (gpu-sim-s11n).

`job_lifecycle.teardown()` removes a disposable tree only when every job submitted from
it is provably terminal (or provably absent); otherwise it REFUSES and names the id.
That refusal is the whole fix for the measured defect -- five jobs exited 127 with
"gpqueue: working directory no longer exists" because a walk's scratch tree was removed
while jobs it had submitted were still queued (20261201t130848-9978e9a3,
t132025-8a5eb82e, t132527-3ecb1b40, t134034-bf8f097c, t134536-8f4781de).

So the mutation restores exactly that: remove the tree regardless of whether the job
ended.  The bound test asserts the tree SURVIVES (and the id is named) while a job is
still queued, so it must fail by AssertionError under this mutation.
"""
MUTATIONS = {
    "s11n_tree_outlives_job":
        "a disposable tree is not removed under a job that has not ended (gpu-sim-s11n)",
}


def apply(root):
    import os
    path = os.path.join(root, "scripts", "job_lifecycle.py")
    with open(path) as f:
        backup = f.read()
    needle = ('    report["refused"] = not report["settled"]\n'
              '    if report["refused"]:\n'
              '        return report\n')
    if needle not in backup:
        raise RuntimeError(
            "s11n_tree_outlives_job mutation did not apply: the settled/refused check moved")
    mutated = backup.replace(
        needle, '    report["refused"] = False  # mutation: remove under a live job\n', 1)
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
