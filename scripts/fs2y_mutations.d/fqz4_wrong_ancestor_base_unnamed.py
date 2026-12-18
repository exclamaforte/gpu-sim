"""Mutation for fqz4_wrong_ancestor_base_named (gpu-sim-fqz4).

The wrong-but-ancestor arm must fail NAMING the offending causal base sha.  This
mutation keeps the rc=1 failure but replaces the naming message with the old
generic metrics.base_commit text, so the bound test's sha assertion fails.

Bound test:
tests/test_gpet_etof_causal_base.py::test_etof_wrong_ancestor_base_is_named_and_landed_branch_rebuilds

The replacement changes the target file's byte length (gpu-sim-96uk).
"""

MUTATIONS = {
    "fqz4_wrong_ancestor_base_unnamed":
        "fqz4: wrong-but-ancestor causal base failure omits the offending base sha (generic message only)"
}


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-etof", "gen_metrics.py")
    backup = open(path).read()
    old = ('        print(\n'
           '            f"FAIL: causal base commit {built.get(\'base_commit\')} is not the "\n'
           '            f"record\'s base_commit {recorded.get(\'base_commit\')}")\n')
    new = ('        print("FAIL: metrics.base_commit differs")  '
           '# MUTATED (gpu-sim-fqz4): omit offending causal base sha\n')
    if backup.count(old) != 1:
        raise RuntimeError(
            "fqz4_wrong_ancestor_base_unnamed: causal base message not found")
    mutated = backup.replace(old, new, 1)
    if mutated == backup or len(mutated) == len(backup):
        raise RuntimeError(
            "fqz4_wrong_ancestor_base_unnamed: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
