"""2z4x plant: the identity prefix must come from the MAIN checkout, not the path you
stand in.

The defect verbatim (measured 2026-12-07): check_repo_identity.classify derived the
prefix from `root.resolve().name`, so `--root .lab/wt/2z4x` demanded '2z4x-' and
REFUSED the correct identity gpu-sim-agent while the main tree passed. This plant
restores exactly that line, so the bound worktree arm must go RED; if it stays green
the row proves nothing about the fix (the 8sjt hollow-row class).
"""
MUTATIONS = {"2z4x_repo_identity":
             "the identity prefix comes from the main checkout, not the path you "
             "stand in (gpu-sim-2z4x)"}


def apply(root):
    import os
    path = os.path.join(root, "scripts", "check_repo_identity.py")
    backup = open(path).read()
    old = "    repo_name = main_checkout_name(root) or root.resolve().name.lower()"
    new = "    repo_name = root.resolve().name.lower()"
    assert backup.count(old) == 1, ("plant site count", backup.count(old))
    with open(path, "w") as f:
        f.write(backup.replace(old, new, 1))
    return backup, path
