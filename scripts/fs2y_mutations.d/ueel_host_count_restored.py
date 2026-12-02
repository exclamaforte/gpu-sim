MUTATIONS = {"ueel_host_count_restored": "ueel: the record takes a host-wide process count again, so another tenant's run moves it"}

def apply(root):
    """Put a host-wide observation back into the committed record -- the defect the PI ruling names.

    The record then changes when a process elsewhere on the host runs the shared binary, so the land's
    staleness stage refuses on any host that is not sterile (the reviewer's plant: a foreign
    /dev/shm/gpusim-hqxw-4mib-REVIEWFOREIGN made the stage red).

    Bound test: tests/test_ueel_run_scope.py::UeelRunScopeTest::
    test_a_host_wide_observation_cannot_move_the_record -- it builds the record from this tree's own log
    with the host-wide line at 0 and at 17 and requires ONE record.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-ueel", "make_metrics.py")
    text = open(path).read()
    old = '''            "hang_return_code": _num(text, "hang_rc"),'''
    if old not in text:
        raise RuntimeError("ueel_host_count_restored: the overrun block is not where it was")
    mutated = text.replace(old, old + '''
            "rank_processes_after": _num(text, "host_note_shared_bin_procs_after"),  # MUTATED''', 1)
    if mutated == text:
        raise RuntimeError("ueel_host_count_restored: mutation changed nothing")
    open(path, "w").write(mutated)
    return text, path
