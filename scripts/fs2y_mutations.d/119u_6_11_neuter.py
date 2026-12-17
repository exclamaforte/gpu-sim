"""Mutation for 119u_6_11_neuter (gpu-sim-119u).

Neuters check_6_11_counts so the injected firing fixture cannot get its
finding; the bound firing test must then fail by assertion.
"""
import os

MUTATIONS = {
    "119u_6_11_neuter":
        "119u: neuter check_6_11_counts (return before comparing typed count to the tree)"
}


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-u2o.6.11.1",
                        "lint_prose_numbers.py")
    backup = open(path).read()
    old = '    bead = "gpu-sim-u2o.6.11"\n'
    new = '    return  # MUTATED: 119u plant neuters check_6_11_counts\n'
    if old not in backup:
        raise RuntimeError("119u_6_11_neuter: check anchor not found")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("119u_6_11_neuter: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
