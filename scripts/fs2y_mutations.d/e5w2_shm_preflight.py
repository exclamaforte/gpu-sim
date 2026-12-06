MUTATIONS = {"e5w2_shm_preflight": "e5w2: neutralize reclaim in shm_preflight.py"}

import os

def apply(root):
    path = os.path.join(root, "scripts", "shm_preflight.py")
    backup = open(path).read()
    # gpu-sim-a8mb: the liveness test now reads through scripts/shm_names.py, so the anchor moved from
    # `if not alive:` to `if not pid_alive(pid):`. The mutation means what it always meant -- reclaim never runs.
    needle = "        if not pid_alive(pid):"
    mutated = backup.replace(needle, "        if False and not pid_alive(pid):", 1)
    if mutated == backup:
        raise RuntimeError("e5w2 mutation anchor not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
