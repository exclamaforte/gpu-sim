"""fs2y mutations for kk5b: remove the ROOT->worktree dirty sync.

The bead measured that a disposable worktree is HEAD, so a mutation the applier leaves
UNCOMMITTED in ROOT was invisible inside it and the bound test graded the wrong tree.
This recipe puts back that state at the production helper: sync_dirty_into does nothing.

Two consumers read this shard, so it exports both shapes they know:
  * scripts/fs2y_mutations.py (this repo's registry: <key>.json + <key>.py, reads
    `apply(root) -> (backup, path)`);
  * the lab's fs2y applier, which reads a MUTATIONS dict whose value is
    (file, symbol, old, new) and does the same symbol-scoped replacement itself.
"""

_FILE = "tests/test_append_only.py"
_SYMBOL = "sync_dirty_into"
# The pre-fix shape: nothing travels from ROOT into the disposable tree.
_OLD = ('    root, wt = Path(root), Path(wt)\n'
        '    applied = []')
_NEW = '    return []  # pre-fix: ROOT dirt never reaches the disposable tree'

# gpu-sim's registry rule (tests/test_fs2y_mutations.py, tests/test_0fr1_shard_format.py):
# MUTATIONS[key] is the DESCRIPTION, and it must equal the .json's `description` byte for
# byte (<= 120 chars). The recipe itself lives in apply(root) below -- this repo's contract,
# not the lab applier's (file, symbol, old, new) tuple.
MUTATIONS = {
    'kk5b_sync_returns_nothing': "sync_dirty_into returns early, so a disposable worktree stays HEAD and the plant is invisible",
}


def apply(root):
    """Mutation for kk5b_sync_returns_nothing: the sync returns before copying anything."""
    import os
    path = os.path.join(str(root), _FILE)
    with open(path) as f:
        backup = f.read()
    n = backup.count(_OLD)
    if n != 1:
        raise RuntimeError("kk5b_sync_returns_nothing: expected exactly 1 anchor, found %d"
                           % n)
    with open(path, "w") as f:
        f.write(backup.replace(_OLD, _NEW, 1))
    return backup, path
