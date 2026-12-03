MUTATIONS = {"8nv5_manifest_count": "8nv5: add undeclared run_hard"}

import os

def apply(root):
    path = os.path.join(root, "scripts", "gate.sh")
    backup = open(path).read()
    # gpu-sim-96uk: the anchor moved when gman's comparison became gate_manifest.py; the
    # feature (a run_hard that is executed but never declared) is still there, so the
    # mutation is repaired rather than deleted. A stale anchor is an ORPHAN mutation: it
    # cannot apply, so the row that would rely on it silently checks nothing.
    anchor = "# gpu-sim-gman: manifest comparison via unit."
    injected = 'run_hard "undeclared plant" true\n\n' + anchor
    mutated = backup.replace(anchor, injected, 1)
    if mutated == backup:
        raise RuntimeError("8nv5 mutation anchor not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
