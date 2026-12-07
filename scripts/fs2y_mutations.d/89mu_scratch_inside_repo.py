"""89mu mutation: choose the gate's scratch dir INSIDE the work tree.

This is the defect the bead exists to remove, re-introduced in its original shape:
a directory inside a git work tree is NOT an independent directory -- `git -C` in it
resolves to the containing repository, so every "clean copy" built there borrows the
real refs (measured: qseq's plant force-moved the real refs/heads/main).

The arm that must die is
tests/test_89mu_tmpdir_isolation.py::test_the_gate_scratch_dir_is_outside_every_work_tree_and_says_so.
"""

MUTATIONS = {"89mu_scratch_inside_repo":
             "89mu: the gate's scratch dir chosen INSIDE the work tree "
             "(the qseq/89mu defect, re-introduced)"}


def apply(root):
    import os

    path = os.path.join(root, "scripts", "gate_tmpdir.py")
    with open(path) as f:
        backup = f.read()
    start = backup.index("def choose():")
    end = backup.index("    return None", start) + len("    return None\n")
    mutant = (
        "def choose():\n"
        "    # MUTATION (89mu): the pre-fix shape -- scratch inside the tree that takes it.\n"
        "    root = Path(__file__).resolve().parents[1]\n"
        "    base = root / '.lab' / 'tmp'\n"
        "    base.mkdir(parents=True, exist_ok=True)\n"
        "    return Path(tempfile.mkdtemp(prefix='gpu-sim-gate-', dir=str(base)))\n"
    )
    mutated = backup[:start] + mutant + backup[end:]
    if mutated == backup:
        raise RuntimeError("89mu mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
