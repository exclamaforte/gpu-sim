MUTATIONS = {"ledger_node_ids_validated": "ledger node id validator"}

_TRACKED_ROW = "tests/fs2y_ledger.d/3s8w_gate_log.json"
_GOOD = '"test": "test_gate_stage_report.test_failing_ids_printed_and_copied"'
_BAD = '"test": "tests/test_nonexistent_file_xyz.py::test_foo"'


def apply(root):
    """Mutation for ledger_node_ids_validated: make a TRACKED row unresolvable.

    gpu-sim-w8sk: the product guard now enumerates git-tracked ledger rows only,
    so adding an untracked plant_bad_row.json no longer reaches it (an untracked
    scratch shard is exactly what the guard must ignore). The mutation must
    change a tracked row's test node, which the guard does read.
    """
    import os
    path = os.path.join(root, *_TRACKED_ROW.split("/"))
    backup = open(path).read()
    if _GOOD not in backup:
        raise RuntimeError("ledger_node_ids_validated: tracked row anchor not found")
    mutated = backup.replace(_GOOD, _BAD, 1)
    if mutated == backup:
        raise RuntimeError("ledger_node_ids_validated: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
