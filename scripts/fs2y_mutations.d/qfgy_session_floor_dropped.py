MUTATIONS = {"qfgy_session_floor_dropped": 'build_row ignores the session floor and estimates the spread per cell again (gpu-sim-qfgy)'}

def apply(root):
    """Make build_row ignore the session-level sigma, restoring the per-cell lottery.

    Bound test: tests/test_qfgy_session_floor.py::QfgySessionFloorTest.test_every_cell_in_a_session_shares_one_threshold
    -- with the session value ignored, two cells in the same run record different within_std_us, which is
    exactly the defect gpu-sim-qfgy names (admission decided per cell by a 20-sample draw).
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-8zqr", "measure.py")
    backup = open(path).read()
    old = "def build_row(d, scale_trials, empty_trials, session_within_us=None):"
    if old not in backup:
        raise RuntimeError("qfgy_session_floor_dropped: build_row is not where it was")
    # ignore the argument at the point of use: the body then takes the per-cell fallback
    old_use = "    if session_within_us is not None:"
    if old_use not in backup:
        raise RuntimeError("qfgy_session_floor_dropped: the session branch moved")
    mutated = backup.replace(old_use, "    if False:  # MUTATED: per-cell estimation again", 1)
    if mutated == backup:
        raise RuntimeError("qfgy_session_floor_dropped: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
