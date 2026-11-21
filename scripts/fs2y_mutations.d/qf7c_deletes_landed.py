MUTATIONS = {"qf7c_deletes_landed": "qf7c pre-submit guard refuses recently-deleted lines (gpu-sim-qf7c)"}

def apply(root):
    import os
    path = os.path.join(root, "scripts", "check_deletes_landed.py")
    backup = open(path).read()
    old = "    return 1 if a.strict else 0"
    mutated = backup.replace(old, "    return 0", 1)
    if mutated == backup:
        raise RuntimeError("qf7c mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
