MUTATIONS = {"t108_string_assembly": "t108: disable the constant-string folder so an assembled checker path is invisible again (gpu-sim-t108)"}

"""Mutation for t108_string_assembly (gpu-sim-t108).

The fix is `_fold_str()`, which resolves `("check_append" + "_only.py")`,
constant f-strings, and `str.join` / `os.path.join` over constants so an
ASSEMBLED checker path is a reference. This mutation disables folding at its
first executable line: every assembled spelling then falls back to the old
literal-only view, and the bound arm (the 94pp/yy6o shape) must go red while
the plain-literal control stays green.

The anchored line is the first statement of _fold_str, not the docstring, so
the module stays importable and the mutation is visible in the diff.
"""


def apply(root):
    import os

    path = os.path.join(root, "scripts", "check_append_only.py")
    backup = open(path).read()
    old = "    if isinstance(node, ast.Constant):\n        return node.value if isinstance(node.value, str) else None\n"
    new = ("    return None  # mutated: constant-string folding disabled (t108)\n"
           "    if isinstance(node, ast.Constant):\n"
           "        return node.value if isinstance(node.value, str) else None\n")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("t108 mutation anchor not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
