"""fs2y mutations for kk5b: remove the ROOT->worktree dirty sync.

The bead measured that a disposable worktree is HEAD, so a mutation the applier leaves
UNCOMMITTED in ROOT was invisible inside it and the bound test graded the wrong tree.
This recipe puts back that state at the production helper: sync_dirty_into does nothing.
"""

MUTATIONS = {
    # The pre-fix shape: nothing travels from ROOT into the disposable tree.
    'kk5b_sync_returns_nothing': ('tests/test_append_only.py', 'sync_dirty_into',
        '    root, wt = Path(root), Path(wt)\n'
        '    applied = []',
        '    return []  # pre-fix: ROOT dirt never reaches the disposable tree'),
}
