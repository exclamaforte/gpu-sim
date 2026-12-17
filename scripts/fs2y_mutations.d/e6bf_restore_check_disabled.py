"""Mutation for e6bf_restore_check_disabled (gpu-sim-e6bf).

Blinds verify_restore's byte-identity comparison so a leaked/corrupted restore
is reported as ok/byte_identical=True.  The bound test
tests/test_e6bf_restore_integrity.py::test_a_corrupted_restore_is_detected_and_reported_as_restore_failure
asserts the corrupted restore is detected, so this mutation makes that row fail
by assertion (the plant bites).
"""
import os

MUTATIONS = {
    "e6bf_restore_check_disabled":
        "e6bf: restore verification returns byte_identical=True unconditionally "
        "(never catches a leaked/corrupt restore)"
}


def apply(root):
    path = os.path.join(root, "scripts", "append_only_restore.py")
    backup = open(path).read()
    old = ("    byte_identical = bool(after_present and after_sha256 == "
           "before_sha256) if before_present else not after_present\n")
    new = "    byte_identical = True  # MUTATED: restore integrity is never checked\n"
    if old not in backup:
        raise RuntimeError("e6bf_restore_check_disabled: verify_restore anchor not found")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("e6bf_restore_check_disabled: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
