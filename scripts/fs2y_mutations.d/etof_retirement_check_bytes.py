"""gpu-sim-etof: make the facts check drop the retirement list from the expected bytes.

The live row exercises this: _jsontext_with_retirement() must keep a tracked
_retired_fact_blocks list in the bytes the CHECK path compares against. With the list
dropped, the check path can never verify a committed retirement (tracked has it, the
expected bytes never would), which is the gpu-sim-etof fix.
"""
MUTATIONS = {"etof_retirement_check_bytes":
             "etof: the check path drops _retired_fact_blocks from the expected bytes"}


def apply(root):
    import os
    path = os.path.join(root, "scripts", "check_docs_model_numbers.py")
    backup = open(path).read()
    old = '        if isinstance(existing.get("_retired_fact_blocks"), list):\n'
    new = '        if False:  # etof mutation\n'
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("etof mutation anchor not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
