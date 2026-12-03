"""Where CPython may have cached a source file's bytecode, and how to drop it.

gpu-sim-96uk + PI ruling (option b, bounded): these two helpers used to live in
scripts/check_append_only.py, the very file the arm observing _restore_one imports -- so a
mutation that reverted the invalidation edited the file the test reads, which is the shape
gpu-sim-sxtg refuses and, before that, the shape no plant can honestly test. Moving them
here draws the DEPENDENCY BOUNDARY the PI named as the general fix: the checker keeps
_restore_one and calls into this module, a mutation can no-op THIS module, and the arm still
observes the checker's restore path. The move is mechanical: unchanged code, unchanged
behaviour.
"""
import glob
import os
import sys


def _bytecode_cache_paths(path):
    """Every place CPython may have cached the bytecode compiled from `path`.

    TWO layouts, because this repo uses both. conftest.py sets
    sys.pycache_prefix to <repo>/.lab/tmp/pycache (gpu-sim-1upd), and under a
    PREFIX the cache does NOT sit beside the source: it is written at
    <prefix>/<absolute source path without its leading '/'>.<tag>.pyc. Nothing
    next to the source is touched, which is why deleting epic_cluster/
    __pycache__ did not fix the flake in gpu-sim-96uk's report. A normal
    interpreter (the checker itself, or a caller without conftest) uses the
    __pycache__ directory instead, so both are candidates here.
    """
    src = os.path.abspath(path)
    stem = os.path.basename(src)
    if stem.endswith(".py"):
        stem = stem[:-3]
    out = []
    prefixes = []
    for cand in (os.environ.get("PYTHONPYCACHEPREFIX"),
                 getattr(sys, "pycache_prefix", None)):
        if cand and os.path.abspath(cand) not in prefixes:
            prefixes.append(os.path.abspath(cand))
    for prefix in prefixes:
        # <prefix>/<abs path minus '/'>.py  ->  .../<stem>.<tag>.pyc in that dir
        base = os.path.join(prefix, src.lstrip(os.sep))
        out.append(os.path.dirname(base))
        if base.endswith(".py"):
            base = base[:-3]
        out.append(base + ".pyc")
        out.append("%s.*.pyc" % base)
    # The repo's OWN prefix, even when this process was started without the env var:
    # conftest.py sets <repo>/.lab/tmp/pycache in the CHILD, and the checker is a plain
    # script whose environment need not carry it. Without this fallback the invalidation
    # would look in the wrong place exactly when it matters (a worktree checker run).
    d = os.path.dirname(src)
    for _ in range(12):
        if os.path.isdir(os.path.join(d, ".lab")):
            pref = os.path.join(d, ".lab", "tmp", "pycache")
            base = os.path.join(pref, src.lstrip(os.sep))[:-3] if src.endswith(".py") else os.path.join(pref, src.lstrip(os.sep))
            out.append("%s.*.pyc" % base)
            break
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    out.append(os.path.join(os.path.dirname(src), "__pycache__", stem + ".*"))
    return out


def _invalidate_bytecode(path):
    """Drop the cached bytecode for `path`; return the count removed.

    gpu-sim-96uk: the plant loop is apply -> run (expect FAIL) -> restore ->
    run (expect PASS), all inside milliseconds. CPython validates a cached .pyc
    on the source's (mtime_second, size) ALONE. A mutation whose replacement
    text has the same byte length therefore leaves the MUTATED .pyc looking
    valid for the RESTORED source, and the restored run imports mutated code --
    the row reports 'restored target did not pass' on whichever machine happens
    to apply and restore inside one clock second. Deleting the cache after every
    restore makes the restored run a measurement of the restored source, which
    is the only thing the row's PASS is supposed to mean.
    """
    removed = 0
    for pat in _bytecode_cache_paths(path):
        for hit in glob.glob(pat):
            try:
                os.remove(hit)
                removed += 1
            except OSError:
                pass
    return removed
