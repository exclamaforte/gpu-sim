MUTATIONS = {"nhsm_transcripts_moved_aside": "the staleness stage moves declared transcripts aside like derived outputs (gpu-sim-nhsm)"}


def apply(root):
    """Move transcripts aside too, breaking commands that read a committed transcript."""
    import os
    path = os.path.join(root, "scripts", "check_metrics_staleness.py")
    backup = open(path).read()
    old = ("    for rel in declared_outputs:\n"
           "        path = exp / rel\n"
           "        if path.exists():\n"
           "            path.unlink()")
    new = ("    for rel in declared_outputs + list(declared_transcripts):\n"
           "        path = exp / rel\n"
           "        if path.exists():\n"
           "            path.unlink()")
    if old not in backup:
        # gpu-sim-c55k: the loop lives inside check()'s try block and operates on the copy
        # (the real tree is never written).
        old = old.replace(
            "    for rel in declared_outputs:\n        path = exp / rel\n        if path.exists():\n            path.unlink()",
            "        for rel in declared_outputs:\n            path = run_dir / rel\n            if path.exists():\n                path.unlink()",
        )
        new = new.replace(
            "    for rel in declared_outputs + list(declared_transcripts):\n        path = exp / rel\n        if path.exists():\n            path.unlink()",
            "        for rel in declared_outputs + list(declared_transcripts):\n            path = run_dir / rel\n            if path.exists():\n                path.unlink()",
        )
    if old not in backup:
        raise RuntimeError("nhsm_transcripts_moved_aside: move loop not found")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("nhsm_transcripts_moved_aside: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
