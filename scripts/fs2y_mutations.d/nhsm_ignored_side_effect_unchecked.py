MUTATIONS = {"nhsm_ignored_side_effect_unchecked": "the staleness stage stops failing on untracked or ignored paths left in the artifact dir (gpu-sim-nhsm)"}


def apply(root):
    """Disable the artifact-directory file-set change check."""
    import os
    path = os.path.join(root, "scripts", "check_metrics_staleness.py")
    backup = open(path).read()
    old = "    if added or removed_files:"
    new = "    if False and (added or removed_files):  # MUTATED: ignore new/removed paths"
    if old not in backup:
        raise RuntimeError("nhsm_ignored_side_effect_unchecked: file-set check not found")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("nhsm_ignored_side_effect_unchecked: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
