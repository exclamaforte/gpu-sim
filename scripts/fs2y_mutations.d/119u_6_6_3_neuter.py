"""Mutation for 119u_6_6_3_neuter (gpu-sim-119u).

Neuters check_6_6_3_constant_boolean so the injected firing fixture cannot get
its finding; the bound firing test must then fail by assertion.
"""
import os

MUTATIONS = {
    "119u_6_6_3_neuter":
        "119u: neuter check_6_6_3_constant_boolean (return before reporting any constant boolean)"
}


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-u2o.6.11.1",
                        "lint_prose_numbers.py")
    backup = open(path).read()
    old = '    bead = "gpu-sim-u2o.6.6.3"\n'
    new = '    return  # MUTATED: 119u plant neuters check_6_6_3_constant_boolean\n'
    if old not in backup:
        raise RuntimeError("119u_6_6_3_neuter: check anchor not found")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("119u_6_6_3_neuter: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
