"""Mutation for f2wn_root_resolution (gpu-sim-f2wn).

Puts the explicit-path resolution back on the SCRIPT's tree (`Path(p).resolve()`, the
pre-fix code) instead of on `--root`. The bound arm runs the production entry with
`--root <other tree> experiments/<id>` and requires rc 0 plus the "1 artifact(s)
checked" line; with the old resolution the path lands outside --root, nothing is
checked, and the arm sees the refusal instead -- so it fails by assertion.
"""
import os

MUTATIONS = {"f2wn_root_resolution":
             "f2wn: resolve explicit artifact paths against the script's tree, not --root"}


def apply(root):
    path = os.path.join(root, "scripts", "check_metrics_staleness.py")
    backup = open(path).read()
    anchor = ("    resolved = (Path(path_arg) if Path(path_arg).is_absolute() "
              "else root / path_arg).resolve()\n")
    mutated = backup.replace(anchor, "    resolved = Path(path_arg).resolve()  # MUTATION\n", 1)
    if mutated == backup:
        raise RuntimeError("f2wn_root_resolution: resolution anchor not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
