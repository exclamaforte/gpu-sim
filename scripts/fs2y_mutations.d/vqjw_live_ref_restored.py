"""Restore the live 'main' ref as the superset guard's base (gpu-sim-vqjw).

The guard pins `PINNED_BASE_SHA = _pinned_base_sha()` (merge-base of HEAD and the trunk,
resolved once).  Handing it the ref name instead is the defect 908405d5 fixed: a land that
adds a shard during a walk then turns the row red, because the base moves and the checkout
does not.  With the base restored to the ref, the bound test's throwaway repo -- main
advanced by a shard, checkout one commit behind -- goes red, which is what the plant must
show.
"""
MUTATIONS = {
    "vqjw_live_ref_restored":
        "the superset guard compares its base against the live main ref again (gpu-sim-vqjw)",
}


def apply(root):
    import os
    path = os.path.join(root, "tests", "test_k9e4_registry_superset.py")
    with open(path) as f:
        backup = f.read()
    needle = "PINNED_BASE_SHA = _pinned_base_sha()"
    if backup.count(needle) != 1:
        raise RuntimeError(
            "vqjw_live_ref_restored mutation did not apply: the pin moved "
            "(%d occurrences of %r)" % (backup.count(needle), needle))
    mutated = backup.replace(
        needle, 'PINNED_BASE_SHA = "main"  # mutation: the live ref, not a pinned commit')
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
