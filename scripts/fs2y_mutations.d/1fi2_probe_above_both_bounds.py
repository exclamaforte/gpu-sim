"""1fi2: move a51h's fabric probe back above BOTH bounds (the old 9999999999 value)."""
import os

MUTATIONS = {
    "1fi2_probe_above_both_bounds":
        "a51h probe value moved above both bounds, so the field cannot tell the fix from its parent (gpu-sim-1fi2)",
}

TARGET = "ABOVE = 1500000000\n"
REPLACEMENT = "ABOVE = 9999999999  # MUTATED: above both bounds\n"


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-a51h", "gen_metrics.py")
    backup = open(path).read()
    if backup.count(TARGET) != 1:
        raise RuntimeError("1fi2_probe_above_both_bounds: the ABOVE assignment is not where it was")
    mutated = backup.replace(TARGET, REPLACEMENT, 1)
    if mutated == backup:
        raise RuntimeError("1fi2_probe_above_both_bounds: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
