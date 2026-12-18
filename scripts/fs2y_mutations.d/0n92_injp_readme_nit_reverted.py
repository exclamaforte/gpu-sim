MUTATIONS = {"0n92_injp_readme_nit_reverted":
             "injp README reverts 66 files to 65 and drops the 6ofy CONSUMERS inventory mention"}


def apply(root):
    """Revert the injp README count and drop the 6ofy consumers paragraph.

    Bound test: tests/test_0n92_injp_readme_66_files.py::
    test_injp_readme_states_66_files_and_6ofy_consumers_inventory -- with the
    old count and no 6ofy mention the test fails.

    The replacement changes the file's byte length (gpu-sim-96uk).
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-injp", "README.md")
    backup = open(path).read()
    good_count = "48 copy-safety-fix artifacts changed, 66 files"
    bad_count = "48 copy-safety-fix artifacts changed, 65 files"
    paragraph = (
        "\nThe `gpu-sim-6ofy` CONSUMERS inventory classifies\n"
        "`experiments/gpu-sim-injp/audit_copy_safe.py` as `not_a_consumer` (`moves_now:\n"
        "False`), added by 17f156d4 (4 files: `scan_consumers.py`, `consumers.json`,\n"
        "`metrics.json`, `output.log`): the scanner matched only the literal path string\n"
        "inside the audit's EXCLUSIONS observed-value signature for `gpu-sim-21no`; the\n"
        "file never imports `measure.py`, calls `nearest_residual`, or reads/writes\n"
        "`residual_us`.")
    if backup.count(good_count) != 1 or backup.count(paragraph) != 1:
        raise RuntimeError("0n92_injp_readme_nit_reverted: corrected README text not found")
    mutated = backup.replace(good_count, bad_count, 1).replace(paragraph, "", 1)
    if mutated == backup or len(mutated) == len(backup):
        raise RuntimeError("0n92_injp_readme_nit_reverted: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
