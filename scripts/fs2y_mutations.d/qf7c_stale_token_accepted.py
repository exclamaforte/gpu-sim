MUTATIONS = {"qf7c_stale_token_accepted": 'the deletes-landed guard accepts a token whose land is not an ancestor of the branch (gpu-sim-qf7c)'}

def apply(root):
    """Disable ONLY the ancestry check in Token.verify.

    The PI ruling's load-bearing addition (gpu-sim-qf7c) is that a token naming a land the branch
    does not contain is a STALE token and is refused: the first cut honoured tokens without asking
    whether the land was still there, which is how the guard printed OK for a deletion a rebase had
    erased.  Every other check (exists, touches the path, adds that exact line) stays intact, so a
    plant for this mutation fails ONLY the ancestry arm -- the property, not the guard.
    """
    import os
    path = os.path.join(root, "scripts", "check_deletes_landed.py")
    backup = open(path).read()
    old = '        if git_rc("merge-base", "--is-ancestor", self.sha, branch, cwd=cwd)[0] != 0:'
    new = '        if False:  # MUTATED: ancestry not checked'
    if old not in backup:
        raise RuntimeError("qf7c_stale_token_accepted: the ancestry check is not where it was")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("qf7c_stale_token_accepted: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
