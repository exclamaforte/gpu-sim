"""w8sk: restore copying ROOT's untracked ledger json into the disposable worktree."""
import os

MUTATIONS = {
    "w8sk_sync_untracked_ledger":
        "w8sk dirty sync copies ROOT untracked tests/fs2y_ledger.d json into the worktree again (gpu-sim-w8sk)",
}

TARGET = '''        # gpu-sim-w8sk: ROOT's untracked tests/fs2y_ledger.d/*.json is workspace
        # scratch, not a committed ledger row. Tests that resolve the ledger
        # enumerate what git tracks; copying a stray file into the disposable
        # worktree turned a green tree red with an opaque node-resolution
        # assertion. Plant shards are written INTO this tree after the sync.
        if (status == "??" and rel.startswith("tests/fs2y_ledger.d/")
                and rel.endswith(".json")):
            continue
'''

REPLACEMENT = '''        pass  # MUTATION: ROOT untracked ledger json is copied into the worktree again
'''


def apply(root):
    path = os.path.join(root, "tests", "test_append_only.py")
    backup = open(path).read()
    if backup.count(TARGET) != 1:
        raise RuntimeError("w8sk_sync_untracked_ledger: sync exclusion anchor moved")
    mutated = backup.replace(TARGET, REPLACEMENT, 1)
    if mutated == backup:
        raise RuntimeError("w8sk_sync_untracked_ledger: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
