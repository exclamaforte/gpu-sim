"""Mutation for 89l8_masked_rows: read the ledger DIRECTORY as a roster again.

89l8 gave the directory readers one shared predicate (check_append_only.ledger_shard_rows),
so a metadata shard is not a row. This mutation reverts the ypdk reader to the shape that
failed at e55207a5 -- every *.json under tests/fs2y_ledger.d/ treated as a row -- and
tombstones.json (keyed by bead id) then has no 'verification' field, so the bound test
must fail. Same rule as xggi's loader mutation, in the reader 89l8 fixed.
"""
import os

MUTATIONS = {"89l8_masked_rows":
             'the ypdk reader treats tombstones.json as a ledger row again (gpu-sim-89l8)'}


def apply(root):
    path = os.path.join(root, "scripts", "check_append_only.py")
    backup = open(path).read()
    old = ('        if isinstance(d.get("entries"), list):\n'
           '            return [e for e in d["entries"] if isinstance(e, dict)]\n'
           '        return None')
    new = ('        if isinstance(d.get("entries"), list):\n'
           '            return [e for e in d["entries"] if isinstance(e, dict)]\n'
           '        return [d]  # MUTATED: a metadata shard is a ledger row again')
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("89l8_masked_rows mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
