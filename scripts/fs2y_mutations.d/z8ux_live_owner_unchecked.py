MUTATIONS = {'z8ux_live_owner_unchecked': 'the reaper forgets that a LIVE process owns gate scratch, so an age floor alone deletes a running gate (gpu-sim-z8ux)'}


def apply(root):
    """Blind the live-owner guard: age alone decides.

    This is the failure the whole classifier exists to prevent -- deleting a running gate's
    scratch corrupts that gate (gpu-sim-c3hd).  One arm reads it: an OLD tree a live process has
    open must be kept whatever its age.
    """
    import os
    path = os.path.join(root, "scripts", "reap_scratch_labs.py")
    backup = open(path).read()
    old = "def owned_by_live_process(path, owners):"
    new = "def owned_by_live_process(path, owners):\n    return False  # MUTATED: age alone decides"
    if old not in backup:
        raise RuntimeError("z8ux_live_owner_unchecked: the guard is not where it was")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("z8ux_live_owner_unchecked: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
