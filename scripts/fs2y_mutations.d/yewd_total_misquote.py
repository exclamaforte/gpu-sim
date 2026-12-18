"""Revert the p3cu rework total to the mis-multiplied 16.86 GB (gpu-sim-yewd)."""
MUTATIONS = {"yewd_total_misquote": "the p3cu rework text repeats the mis-multiplied 16.86 GB total instead of 12.84 GB = 11.95 GiB (gpu-sim-yewd)"}


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-p3cu", "FINDINGS.md")
    backup = open(path).read()
    old = "170 such segments (12.84 GB = 11.95 GiB, zero live owners)"
    new = "170 such segments (16.86 GB, zero live owners)"
    if old not in backup:
        raise RuntimeError("yewd_total_misquote: the corrected total is not where it was")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("yewd_total_misquote: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
