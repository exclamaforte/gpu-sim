MUTATIONS = {"hyhk_window_dropped": 'the deletes-landed guard protects every deleted line instead of only recently-added ones (gpu-sim-hyhk)'}

def apply(root):
    """Drop the window condition from the guard's VERDICT.

    This is the regression gpu-sim-hyhk records: the rework that made the exemption a verified claim
    about a land lost the 'is this line even protected?' condition, so every deleted line became a
    violation and a line older than the window (which no token can name a land for) could never be
    cleared.  The plant reproduces it exactly, one condition wide.
    """
    import os
    path = os.path.join(root, "scripts", "check_deletes_landed.py")
    backup = open(path).read()
    old = "            if not land:"
    new = "            if False:  # MUTATED: the window is not consulted"
    if old not in backup:
        raise RuntimeError("hyhk_window_dropped: the window condition is not where it was")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("hyhk_window_dropped: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
