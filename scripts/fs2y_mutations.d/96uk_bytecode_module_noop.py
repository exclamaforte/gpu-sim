MUTATIONS = {"96uk_bytecode_module_noop": "96uk: the bytecode invalidation becomes a no-op, so a same-length restore serves the mutated module again"}

def apply(root):
    """Make _invalidate_bytecode delete nothing -- the defect, in the module that owns it.

    PI ruling (option b, bounded): the invalidation used to live in check_append_only.py, the
    file the bound arm imports, so a plant that reverted it edited the file under test (the
    gpu-sim-sxtg shape). Extracting the helpers into scripts/bytecode_cache.py draws the
    dependency boundary: this mutation edits THAT module, _restore_one still calls it, and the
    arm still observes _restore_one's effect -- which is the stale-bytecode read.

    Bound test: tests/test_96uk_mutation_byte_length.py::BytecodeInvalidationTest::
    test_a_restore_invalidates_the_cached_bytecode -- it restores a same-length mutation
    through the checker's own _restore_one and requires a FRESH interpreter to see the
    restored source. With this mutation the child prints the mutated value again.
    """
    import os
    path = os.path.join(root, "scripts", "bytecode_cache.py")
    backup = open(path).read()
    old = "    removed = 0\n    for pat in _bytecode_cache_paths(path):"
    if old not in backup:
        raise RuntimeError("96uk_bytecode_module_noop: the invalidation loop is not where it was")
    mutated = backup.replace(
        old,
        "    removed = 0\n    return removed  # MUTATED: delete nothing\n"
        "    for pat in _bytecode_cache_paths(path):", 1)
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
