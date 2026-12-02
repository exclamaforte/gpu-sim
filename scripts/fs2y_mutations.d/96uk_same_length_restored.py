MUTATIONS = {"96uk_same_length_restored": "96uk: a mutation is made same-length again, so a restore depends on the cache invalidation alone"}

def apply(root):
    """Undo the byte-length fix on v5l3_pin_coverage, restoring the exact defect.

    v5l3_pin_coverage rewrites 'OMP_NUM_THREADS=1' to 'OMP_NUM_THREADS=2  # 96uk' so the
    mutated run.sh is 7 bytes longer than the original. Dropping the suffix makes it
    byte-identical in length again -- the precondition for a mutated .pyc to be served to
    the RESTORED source inside one clock second (gpu-sim-96uk).

    Bound test: tests/test_96uk_mutation_byte_length.py::MutationByteLengthTest::
    test_every_mutation_changes_byte_length -- it measures every registered mutation in one
    reused copy and fails naming the delta-0 mutation.
    """
    import os
    path = os.path.join(root, "scripts", "fs2y_mutations.d", "v5l3_pin_coverage.py")
    backup = open(path).read()
    mutated = backup.replace('"OMP_NUM_THREADS=2  # 96uk"', '"OMP_NUM_THREADS=2"', 1)
    if mutated == backup:
        raise RuntimeError("96uk_same_length_restored: the length fix is not where it was")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
