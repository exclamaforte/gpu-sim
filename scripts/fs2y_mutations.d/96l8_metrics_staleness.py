MUTATIONS = {"96l8_metrics_staleness": '96l8: metrics compared to itself again (measuring mode never re-executed)'}


def apply(root):
    """Put the vacuous comparison back: compare metrics.json with ITSELF instead of a fresh measurement.

    That is what the gate's jeb.2 stage does (run.sh with no args, before == after by construction), and
    with it tests/test_96l8_metrics_staleness.py::test_a_stale_record_FAILS fails BY ASSERTION: the stale
    record is reported as matching.
    """
    import os
    path = os.path.join(root, "scripts", "check_metrics_staleness.py")
    backup = open(path).read()
    needle = "    after = metrics.read_bytes() if metrics.exists() else b\"\""
    if needle not in backup:
        raise RuntimeError("96l8_metrics_staleness mutation did not apply: the comparison moved")
    with open(path, "w") as f:
        f.write(backup.replace(needle, "    after = committed  # PRE-FIX: compared to itself, always equal", 1))
    return backup, path
