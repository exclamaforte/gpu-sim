"""vxle: drop the workspace-dependent test from the reviewed list.

The defect vxle fixes is a test whose result is a property of the DEVELOPER'S
checkout being listed as an ordinary id -- so the gate treats it as a candidate
and a single tracked edit there fails both sides. This mutation removes the
entry that fixes it, i.e. restores the pre-vxle state.

tests/test_vxle_env_sensitive_ids.py must then FAIL BY ASSERTION (the id is no
longer declared, and the staleness test refuses the opposite direction).
"""
MUTATIONS = {
    "vxle_undeclared_workspace_test":
        "vxle: the reviewed list no longer declares the workspace-dependent 94pp test",
}

ENTRY = ("test_94pp_read_only_integration.test_read_only_mode_is_not_refused_in_the_integration_tree"
         "  location-dependent")


def apply(root):
    import os
    path = os.path.join(root, "tests", "environment_sensitive_ids.txt")
    backup = open(path).read()
    kept = [line for line in backup.splitlines(True)
            if not line.startswith(ENTRY)]
    if len(kept) == len(backup.splitlines(True)):
        raise RuntimeError("vxle mutation did not apply: the 94pp entry is gone "
                           "(the list moved; re-point the mutation)")
    with open(path, "w") as f:
        f.writelines(kept)
    return backup, path
