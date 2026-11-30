MUTATIONS = {"ueel_segment_reap": "ueel: killed ranks' /dev/shm segments are left behind (reap_segments removed)"}


def apply(root):
    """Remove the segment reap from run_ranks' teardown -- the 2026-11-30 behaviour.

    Then a rank that overruns leaves its /dev/shm segment behind, and
    tests/test_ueel_rank_teardown.py::test_an_overrunning_rank_leaves_no_process_and_no_segment
    fails BY ASSERTION on the empty-glob check (it is not a run that fails to happen).
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-hqxw", "run_ranks.py")
    backup = open(path).read()
    needle = "            reap_segments(run_id, {p.pid for p in procs.values()})"
    if needle not in backup:
        raise RuntimeError("ueel_segment_reap mutation did not apply: the reap call moved")
    with open(path, "w") as f:
        f.write(backup.replace(needle, "            pass  # PRE-FIX: segments left for a human", 1))
    return backup, path
