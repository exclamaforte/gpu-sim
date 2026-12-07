"""Mutation for 18dj_headroom_preflight (gpu-sim-18dj).

Removes the gate's headroom preflight so a gate started inside the metadata band runs
the whole suite it cannot finish, then fails at the stage declared near the end -- the
exact state aae46030 shipped. The bound test drives scripts/gate.sh with a failing
probe and requires a refusal BEFORE the stage loop; with the refusal gone the stage
loop starts (and the suite stage runs), so the test fails by assertion.
"""
import os

MUTATIONS = {"18dj_headroom_preflight":
             "18dj: run the suite even when metadata headroom is below the floor"}


def apply(root):
    path = os.path.join(root, "scripts", "gate.sh")
    backup = open(path).read()
    anchor = "if ! python3 scripts/check_fs_headroom.py; then"
    mutated = backup.replace(anchor, "if false; then  # MUTATION", 1)
    if mutated == backup:
        raise RuntimeError("18dj_headroom_preflight: preflight anchor not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
