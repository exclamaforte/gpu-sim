"""Reintroduce the m3q6 disagreement in the shared rule.

`is_row_path` is what stops the base-side enumeration (`ls-tree -r`, recursive) from counting
the retired/ subtree as live rows.  Loosening it to "any .json" restores the defect exactly:
the archived row becomes a base row that the live enumeration can never see, and the loss check
reports a retirement as a loss.
"""
MUTATIONS = {"m3q6_ledger_rows": "m3q6: every reader enumerates the ledger with the same one-level rule (gpu-sim-m3q6)"}


def apply(root):
    import os
    path = os.path.join(root, "scripts", "ledger_rows.py")
    backup = open(path).read()
    needle = '''    parts = path.split("/")
    return (len(parts) == 3 and parts[0] == "tests" and parts[1] == "fs2y_ledger.d"
            and parts[2].endswith(".json"))'''
    if needle not in backup:
        raise RuntimeError("m3q6 mutation did not apply: the row rule moved")
    mutated = backup.replace(needle, '    return path.endswith(".json")   # mutation: recursive', 1)
    if mutated == backup:
        raise RuntimeError("m3q6 mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
