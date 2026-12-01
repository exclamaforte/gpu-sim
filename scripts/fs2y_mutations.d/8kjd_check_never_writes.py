"""Mutation for gpu-sim-8kjd: make the drift check regenerate instead of failing."""
MUTATIONS = {"8kjd_check_never_writes":
             "8kjd: the facts check silently rewrites docs/model_facts.json on drift"}


def apply(root):
    import os
    path = os.path.join(root, "scripts", "check_docs_model_numbers.py")
    backup = open(path).read()
    old = "        if args.write:\n"
    new = "        if True:\n"
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("8kjd mutation anchor not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
