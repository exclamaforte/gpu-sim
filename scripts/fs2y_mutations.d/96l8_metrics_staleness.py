MUTATIONS = {"96l8_metrics_staleness": '96l8: metrics compared to itself again (measuring mode never re-executed)'}


def apply(root):
    """Put the vacuous comparison back: compare metrics.json with ITSELF instead of a fresh measurement.

    That is what the gate's jeb.2 stage does (run.sh with no args, before == after by construction), and
    with it tests/test_96l8_metrics_staleness.py::test_a_stale_record_FAILS fails BY ASSERTION: the stale
    record is reported as matching.

    gpu-sim-c55k moved WHERE the fresh bytes are read from (the copy the measuring mode runs in,
    not the tree itself) and this plant was re-pointed the same day the append-only stage caught
    it: 'ledger test-id resolution: 96l8_metrics_staleness mutation did not apply: the comparison
    moved'. The plant's MEANING is unchanged -- the comparison must become vacuous -- so the test
    it binds still fails on it.
    """
    import os
    path = os.path.join(root, "scripts", "check_metrics_staleness.py")
    backup = open(path).read()
    needle = '        after = metrics_copy.read_bytes() if metrics_copy.exists() else b""'
    if needle not in backup:
        raise RuntimeError("96l8_metrics_staleness mutation did not apply: the comparison moved")
    with open(path, "w") as f:
        f.write(backup.replace(
            needle,
            "        after = committed  # PRE-FIX: compared to itself, always equal", 1))
    return backup, path
