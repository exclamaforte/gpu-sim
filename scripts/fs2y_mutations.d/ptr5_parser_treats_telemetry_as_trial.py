MUTATIONS = {"ptr5_parser_treats_telemetry_as_trial": "the trial parser stops skipping harness telemetry, so a mem line is read as a k=1 trial (gpu-sim-ptr5)"}


def apply(root):
    """Drop the `if "time_ms" not in o: continue` guard from parse_trials.

    Bound test: tests/test_ptr5_passes_mode.py::test_harness_telemetry_is_not_a_trial -- with the
    guard gone the harness's {"mem": ...} line becomes a trial, and on a K=2 corpus the k check
    refuses the run (the exact defect the smoke found in gpqueue job 20261207t051348-451a6b61).
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-8zqr", "measure.py")
    text = open(path).read()
    old = '        if "time_ms" not in o:\n            continue                       # harness telemetry (mem/counters), not a trial\n'
    if text.count(old) != 1:
        raise RuntimeError("ptr5_parser_treats_telemetry_as_trial: the telemetry guard is not where it "
                           "was (%d hits)" % text.count(old))
    open(path, "w").write(text.replace(old, "", 1))
    return text, path
