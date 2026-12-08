"""fs2y mutations for eedx: put back the UNSERIALIZED read-modify-write.

The bead measured a lost update: registry_lock did not exist, two writers could
interleave (B appends between A's read and A's truncating rewrite) and one live record
vanished. This recipe removes the lock from the production helper, so the concurrent
arm must go red exactly as the defect did.

Two consumers read this shard, so it exports both shapes they know:
  * scripts/fs2y_mutations.py (this repo's registry: <key>.json + <key>.py, reads
    `apply(root) -> (backup, path)`);
  * the lab's fs2y applier, which reads a MUTATIONS dict whose value is
    (file, symbol, old, new) and does the same symbol-scoped replacement itself.
"""

# The pre-fix shape: the context manager exists but serializes nothing.
_OLD = ('    with open(lock, "a+") as lf:\n'
        '        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)\n'
        '        try:\n'
        '            yield\n'
        '        finally:\n'
        '            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)')
_NEW = '    yield  # pre-fix: no lock, so two writers interleave'

# gpu-sim's registry rule (tests/test_fs2y_mutations.py, tests/test_0fr1_shard_format.py):
# MUTATIONS[key] is the DESCRIPTION and must equal the .json's `description` byte for byte
# (<= 120 chars). The recipe lives in apply(root) below -- this repo's contract, not the
# lab applier's (file, symbol, old, new) tuple.
MUTATIONS = {
    'eedx_no_lock_at_all': "registry_lock yields without the flock, so two writers interleave and a live record is lost",
}


def apply(root):
    """Mutation for eedx_no_lock_at_all: registry_lock yields without taking the lock."""
    import os
    path = os.path.join(str(root), "scripts", "appendonly_worktrees.py")
    with open(path) as f:
        backup = f.read()
    # The anchor must be unique AND inside registry_lock: the same flock pair appears in
    # the record path only through this helper, so one occurrence is the whole contract.
    n = backup.count(_OLD)
    if n != 1:
        raise RuntimeError("eedx_no_lock_at_all: expected exactly 1 lock block, found %d"
                           % n)
    with open(path, "w") as f:
        f.write(backup.replace(_OLD, _NEW, 1))
    return backup, path
