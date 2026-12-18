"""vkbf: restore the misleading 'verification tally: plants' label in the checker."""
import os

MUTATIONS = {
    "vkbf_declared_label":
        "vkbf restore misleading verification tally: plants label (gpu-sim-vkbf)",
}

TARGET = '''    return (f"verification declared: mutation_plant {n_plant}/{len(entries)}, "
            f"positive_only {n_pos}, collect_only {n_collect}, exempt {n_exempt}")
'''

REPLACEMENT = '''    return (f"verification tally: plants {n_plant}/{len(entries)}, "
            f"positive {n_pos}, collect {n_collect}, exempt {n_exempt}")
'''


def apply(root):
    path = os.path.join(root, "scripts", "check_append_only.py")
    backup = open(path).read()
    if backup.count(TARGET) != 1:
        raise RuntimeError("vkbf_declared_label: declared census return anchor moved")
    mutated = backup.replace(TARGET, REPLACEMENT, 1)
    if mutated == backup:
        raise RuntimeError("vkbf_declared_label: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
