"""q2lx: restore the re.sub per-char underscore slug that disagreed with gate.sh."""
import os

MUTATIONS = {
    "q2lx_slug_parity":
        "q2lx restore per-char underscore python slug divergent from shell (gpu-sim-q2lx)",
}

TARGET = '''    return re.sub(r"[^A-Za-z0-9_-]", "", name.replace(" ", "_").replace("/", "_"))
'''

REPLACEMENT = '''    return re.sub(r"[^A-Za-z0-9_-]", "_", name.strip())  # MUTATION: old divergent slug
'''


def apply(root):
    path = os.path.join(root, "scripts", "gate_stage_report.py")
    backup = open(path).read()
    if backup.count(TARGET) != 1:
        raise RuntimeError("q2lx_slug_parity: slug transform anchor moved")
    mutated = backup.replace(TARGET, REPLACEMENT, 1)
    if mutated == backup:
        raise RuntimeError("q2lx_slug_parity: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
