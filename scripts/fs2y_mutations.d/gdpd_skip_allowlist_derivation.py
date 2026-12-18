MUTATIONS = {"gdpd_skip_allowlist_derivation": (
    "find_session_file_cwd_scoped derivation reverted to stale harness-disagreement wording")}


def apply(root):
    """Put the stale harness-disagreement wording back under the find_session_file skip key.

    Bound test: tests/test_gdpd_skip_allowlist_derivation.py::
    test_allowlist_value_describes_the_real_skip_condition
    """
    import os
    path = os.path.join(root, "tests", "skip_allowlist.json")
    backup = open(path).read()
    stale = "harness session_root_key disagrees with fixture; skip until harness fixed"
    good = ("harness exposes find_session_file and session_root_key, so _FIND_SESSION_CWD_SCOPED is "
            "true and the test runs; the skip fires only when the harness at LAB_HARNESS_ROOT lacks "
            "lab.py, find_session_file or session_root_key")
    if backup.count(good) != 1:
        raise RuntimeError("gdpd_skip_allowlist_derivation: the truthful derivation is not where it was")
    mutated = backup.replace(good, stale, 1)
    if mutated == backup:
        raise RuntimeError("gdpd_skip_allowlist_derivation: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
