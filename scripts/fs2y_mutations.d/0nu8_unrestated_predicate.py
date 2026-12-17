"""0nu8: disable the D_u<2 / N>2*D_u config-unit predicate.

The repo-wide synthetic un-restated plants must fail by assertion when this
mutation suppresses pred_trips (gpu-sim-0nu8 Gap 1 liveness).
"""
import os

MUTATIONS = {
    "0nu8_unrestated_predicate":
        "0nu8: disable config-unit predicate so un-restated violations pass",
}

TARGET = '''            pred_trips = (d_u < 2) or (n_usable > 2 * d_u)
'''

REPLACEMENT = '''            pred_trips = False  # MUTATION: suppress config-unit predicate (gpu-sim-0nu8)
'''


def apply(root):
    path = os.path.join(root, "scripts", "check_metrics_config_units.py")
    backup = open(path).read()
    if backup.count(TARGET) != 1:
        raise RuntimeError("0nu8_unrestated_predicate: pred_trips block moved")
    mutated = backup.replace(TARGET, REPLACEMENT, 1)
    if mutated == backup:
        raise RuntimeError("0nu8_unrestated_predicate: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
