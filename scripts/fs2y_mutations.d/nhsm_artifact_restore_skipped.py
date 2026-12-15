MUTATIONS = {"nhsm_artifact_restore_skipped": "the staleness stage leaves the artifact directory dirty after a check (gpu-sim-nhsm)"}


def apply(root):
    """Skip both restoration steps, so a check leaves its run's bytes behind."""
    import os
    path = os.path.join(root, "scripts", "check_metrics_staleness.py")
    backup = open(path).read()
    old = ("    finally:\n"
           "        try:\n"
           "            restored, removed = _restore_touched(root, before_status)\n"
           "        except OSError as exc:\n"
           "            restore_errors.append(\"cannot restore tracked paths: %s\" % exc)\n"
           "        try:\n"
           "            _restore_artifact_snapshot(exp, before_snapshot)\n"
           "        except OSError as exc:\n"
           "            restore_errors.append(\"cannot restore the artifact directory: %s\" % exc)")
    new = ("    finally:\n"
           "        restored, removed = [], []  # MUTATED: leave the artifact directory dirty")
    if old not in backup:
        raise RuntimeError("nhsm_artifact_restore_skipped: restore call not found")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("nhsm_artifact_restore_skipped: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
