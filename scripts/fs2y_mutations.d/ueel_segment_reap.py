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
    # Match the CALL, not its argument text. The exact-argument needle was correct once and went stale the
    # moment the call was widened to accept the launcher pid, and the walk then reported "mutation did not
    # apply: the reap call moved" -- which certifies NOTHING while looking like a refusal. A shape match
    # survives any widening of the owners set, and the miss is still loud.
    import re
    pat = re.compile(r"^(            reap_segments\(run_id, .*\))$", re.M)
    hits = pat.findall(backup)
    if len(hits) != 1:
        raise RuntimeError("ueel_segment_reap mutation did not apply: expected exactly one reap_segments("
                           "run_id, ...) call line in run_ranks.py, found %d" % len(hits))
    with open(path, "w") as f:
        f.write(pat.sub("            pass  # PRE-FIX: segments left for a human", backup, count=1))
    return backup, path
