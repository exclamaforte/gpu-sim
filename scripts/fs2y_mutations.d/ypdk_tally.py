MUTATIONS = {"ypdk_tally": "ypdk verification tally in checker (gpu-sim-ypdk)"}

def apply(root):
    """Mutation for ypdk_tally: remove the tally print block."""
    import os
    path = os.path.join(root, "scripts", "check_append_only.py")
    backup = open(path).read()
    old = '    # ypdk: print the verification tally so the coverage gap is visible on every run.\n    if not child:\n        print(verification_tally(entries, EXEMPT_ROWS))\n'
    new = ""
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("ypdk tally mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
