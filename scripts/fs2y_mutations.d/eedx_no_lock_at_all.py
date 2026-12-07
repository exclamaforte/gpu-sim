"""fs2y mutations for eedx: put back the UNSERIALIZED read-modify-write.

The bead measured a lost update: registry_lock did not exist, two writers could
interleave (B appends between A's read and A's truncating rewrite) and one live record
vanished. This recipe removes the lock from the production helper, so the concurrent
arm must go red exactly as the defect did.
"""

MUTATIONS = {
    # The pre-fix shape: the context manager exists but serializes nothing.
    'eedx_no_lock_at_all': ('scripts/appendonly_worktrees.py', 'registry_lock',
        '    with open(lock, "a+") as lf:\n'
        '        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)\n'
        '        try:\n'
        '            yield\n'
        '        finally:\n'
        '            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)',
        '    yield  # pre-fix: no lock, so two writers interleave'),
}
