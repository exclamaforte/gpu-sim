"""a225: put the pre-a225 misquote back into qlac's SUITE.md.

The defect is the record quoting "1 failed, 1388 passed, 17 skipped, 4
deselected in 898.92 s" for a capture whose last line is "1 failed, 1390
passed, 17 skipped, 4 deselected, 4 warnings in 982.51 s (0:16:22)". This
mutation restores the exact pre-fix text, so
tests/test_a225_suite_record_truth.py::test_the_doc_quotes_what_the_capture_said
must FAIL BY ASSERTION (and the retired-claims arm names the values).

The mutant changes the target's byte length (the misquote is shorter), so
96uk's same-length trap does not apply.
"""
MUTATIONS = {
    "a225_suite_record_misquote":
        "a225: the qlac record quotes the pre-fix capture summary again (1388 passed / 898.92 s)",
}

OLD = ("1 failed, 1390 passed, 17 skipped, 4 deselected, 4 warnings "
       "in 982.51 s (0:16:22)")
NEW = "1 failed, 1388 passed, 17 skipped, 4 deselected in 898.92 s"


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-qlac", "SUITE.md")
    backup = open(path).read()
    if OLD not in backup:
        raise RuntimeError(
            "a225 mutation did not apply: the corrected capture summary moved "
            "(the record is no longer the one this plant reverts)")
    text = backup.replace(OLD, NEW, 1)
    with open(path, "w") as f:
        f.write(text)
    return backup, path
