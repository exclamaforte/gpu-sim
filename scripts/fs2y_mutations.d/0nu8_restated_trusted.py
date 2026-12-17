"""0nu8: trust a restated effective count without cross-checking the corpus.

The tampered-restatement plant must fail by assertion when this mutation makes
the declared == computed check always take the continue branch (gpu-sim-0nu8
Gap 2 liveness).
"""
import os

MUTATIONS = {
    "0nu8_restated_trusted":
        "0nu8: trust restated effective counts without source-corpus cross-check",
}

TARGET = '''                if _declared_matches(declared, computed):
                    continue
'''

REPLACEMENT = '''                if True or _declared_matches(declared, computed):  # MUTATION: trust restated count (gpu-sim-0nu8)
                    continue
'''


def apply(root):
    path = os.path.join(root, "scripts", "check_metrics_config_units.py")
    backup = open(path).read()
    if backup.count(TARGET) != 1:
        raise RuntimeError("0nu8_restated_trusted: declared==computed block moved")
    mutated = backup.replace(TARGET, REPLACEMENT, 1)
    if mutated == backup:
        raise RuntimeError("0nu8_restated_trusted: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
