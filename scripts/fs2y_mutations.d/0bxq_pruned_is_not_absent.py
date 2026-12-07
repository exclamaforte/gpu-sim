"""gpu-sim-0bxq: put the pruned-is-absent regression back.

The defect main was red for: a cited job id with no record was reported as a violation, so an
artifact whose records the store has PRUNED turned the tree red with nobody touching it. The guard
now classifies three ways; this mutation collapses the third state back into the second, which is
exactly the old code. The bound arm (`a_job_id_older_than_the_store_is_unverifiable_now...`) then
sees a violation where it asserts none, so the plant fails -- the only thing that makes the
three-state rule more than a comment.
"""
MUTATIONS = {"0bxq_pruned_is_not_absent":
             "0bxq: a pruned job id is UNVERIFIABLE-NOW, not a violation (gpu-sim-0bxq)"}


def apply(root):
    import os
    path = os.path.join(root, "scripts", "check_gpu_spawns.py")
    backup = open(path).read()
    needle = ("                    if oldest is not None and _id_time(j) < _id_time(oldest):\n"
              "                        pruned.append(j)\n")
    if needle not in backup:
        raise RuntimeError("0bxq mutation did not apply: the retention boundary moved")
    mutated = backup.replace(
        needle,
        "                    if False:   # mutation: a pruned id is ABSENT again\n"
        "                        pruned.append(j)\n", 1)
    if mutated == backup:
        raise RuntimeError("0bxq mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
