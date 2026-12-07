"""gpu-sim-narz plant: the OLD checker is read from the LIVE TRUNK again.

This is the defect verbatim -- `git show <base>:scripts/check_gate_citations.py`, the
branch the fix lands into. It cannot hide in a git-archive copy (there is no object
store, git fails and the code falls back to the fixture), so the bound arm calls
old_checker_source() in a REAL checkout: with this plant restored the arms go red there,
which is exactly where the P0 was measured (clean clone of main c652f08d).
"""
MUTATIONS = {"gpu-sim-narz":
             "the OLD checker is a COMMITTED FIXTURE, not the live trunk "
             "(gpu-sim-narz)"}


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-qseq", "plants.py")
    backup = open(path).read()
    old = "    if not PINNED_OLD.is_file():"
    new = ('    _r = git(REPO, "show", f"{base}:scripts/check_gate_citations.py")\n'
           '    if _r.returncode == 0:\n'
           '        return _r.stdout      # MUTANT: the live trunk is the baseline again\n'
           '    if not PINNED_OLD.is_file():')
    assert backup.count(old) == 1, ("plant site count", backup.count(old))
    with open(path, "w") as f:
        f.write(backup.replace(old, new, 1))
    return backup, path
