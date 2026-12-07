MUTATIONS = {"hkro_fast_marker_dropped": 'a --fast gate stops writing the skipped_suite marker, so its dir cannot say the suite did not run (gpu-sim-hkro)'}

def apply(root):
    """Drop the fast-mode marker write, keeping RUN.json.

    The marker is what makes the gate DIRECTORY answer "did the suite run?" without parsing JSON, and
    what scripts/check_gate_citation_scope.py keys on.  A plant that removes it must fail the arm that
    asserts the marker exists -- the property (a --fast gate dir says so), not the whole record.
    """
    import os
    path = os.path.join(root, "scripts", "gate_record.py")
    backup = open(path).read()
    old = "    if not suite_ran:\n        marker.write_text("
    new = "    if False:  # MUTATED: suite-not-run marker not written\n        marker.write_text("
    if old not in backup:
        raise RuntimeError("hkro_fast_marker_dropped: the marker write is not where it was")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("hkro_fast_marker_dropped: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
