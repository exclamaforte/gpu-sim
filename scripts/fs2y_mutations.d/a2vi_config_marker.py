MUTATIONS = {"a2vi_config_marker": "a2vi: remove -m not multiproc marker from lab.config.json"}

"""Mutation for a2vi_config_marker."""
import json, os

def apply(root):
    path = os.path.join(root, "lab.config.json")
    backup = open(path).read()
    d = json.loads(backup)
    d["tests"]["command"] = [c for c in d["tests"]["command"]
                             if c not in ("-m", "not multiproc")]
    mutated = json.dumps(d, indent=2) + "\n"
    if mutated == backup:
        raise RuntimeError("a2vi mutation anchor not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
