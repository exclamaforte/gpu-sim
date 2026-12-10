"""Mutation for append_only_metadata_shards: put the metadata shard back in as a row.

Reverts load_ledger_entries() to its pre-fix shape -- every *.json under
tests/fs2y_ledger.d/ is appended as a ledger row, so the br1l tombstone
(tombstones.json, keyed by bead id) becomes a row with no 'test' field.  The
bound test must then fail: it asserts the metadata shard contributes no entry.
"""
import os

MUTATIONS = {"append_only_metadata_shards":
             'check_append_only appends a metadata shard (tombstones.json) as a ledger row (gpu-sim-xggi)'}


def apply(root):
    path = os.path.join(root, "scripts", "check_append_only.py")
    backup = open(path).read()
    old = '''                if isinstance(d, dict) and "name" not in d:
                    if isinstance(d.get("entries"), list):
                        entries.extend(d["entries"])
                    continue
                entries.append(d)'''
    new = '''                entries.append(d)'''
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("append_only_metadata_shards mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
