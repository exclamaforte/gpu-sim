"""1fl2: put the pre-bbx5 claims back into the fabric-band paragraph.

The defect is the paragraph quoting the retired analysis (5 of 12 flip, 8.79%
worst-case regret) after bbx5 re-derived the numbers. This mutation restores two
of those claims, i.e. the pre-fix text.

tests/test_1fl2_doc_numbers.py must then FAIL BY ASSERTION (the retired-claims
test names them, and the provenance test reports 8.79 as absent from the landed
record).
"""
MUTATIONS = {
    "1fl2_retired_table_restored":
        "1fl2: the paragraph quotes the retired 5-of-12 / 8.79% analysis again",
}

OLD_N = "6 of the 12 rows flip"
# 96uk: the mutant must CHANGE the target's byte length, or the restored run can be
# served the mutated bytecode. The bare pre-fix count nets -1 byte against the two
# replacements, which is exactly the same-length trap
# tests/test_96uk_mutation_byte_length.py refuses; carry the old invariant count too.
NEW_N = "5 of 12 100x8 rows flip, and 7 are fabric-invariant"
OLD_R = "3.3176%, carried by 405b default all_gather batch=1"
NEW_R = "8.79%, carried by 405b default all_gather batch=1"


def apply(root):
    import os
    path = os.path.join(root, "docs", "training-parallelism-sim.md")
    backup = open(path).read()
    text = backup
    for old, new, what in ((OLD_N, NEW_N, "the row count"),
                           (OLD_R, NEW_R, "the worst-case regret")):
        if old not in text:
            raise RuntimeError("1fl2 mutation did not apply: %s moved (the paragraph is no "
                               "longer the one this plant reverts)" % what)
        text = text.replace(old, new, 1)
    with open(path, "w") as f:
        f.write(text)
    return backup, path
