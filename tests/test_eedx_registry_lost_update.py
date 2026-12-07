"""gpu-sim-eedx: the append-only worktree registry must not lose a concurrent record.

MECHANISM (measured in a scratch root, deterministic): the registry is the SHARED file in
the main checkout's .lab/tmp/appendonly-worktrees.jsonl, and `unrecord`/`reap` rewrote it
whole:

    registry = ['/a'];  A: read -> ['/a'];  B: append('/b');  A: write(['/a'])
    after    -> ['/a']            # '/b' is GONE

A LIVE record, not just a stale one, so a leaked tree becomes invisible to the next reap --
the exact failure the registry exists to prevent.

Fix: one exclusive `registry_lock()` (flock) around every read-modify-write, the append
included, and `write_records()` renames a temp file into place so no reader or crash can
see a truncated registry.

Every fixture is a scratch root OUTSIDE every repository, passed via
APPENDONLY_MAIN_ROOT, and each asserts that before writing anything.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "appendonly_worktrees.py"


def scratch_root():
    base = pathlib.Path(os.path.expanduser("~/.cache"))
    base.mkdir(parents=True, exist_ok=True)
    d = pathlib.Path(tempfile.mkdtemp(prefix="eedx-", dir=str(base)))
    top = subprocess.run(["git", "-C", str(d), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    assert top.returncode != 0, (
        "fixture must be OUTSIDE every repository, but %s resolves to %r"
        % (d, top.stdout.strip()))
    return d


def run_script(root, *argv, check=True):
    env = dict(os.environ, APPENDONLY_MAIN_ROOT=str(root))
    r = subprocess.run([sys.executable, str(SCRIPT), *argv],
                       capture_output=True, text=True, env=env)
    if check and r.returncode != 0:
        raise AssertionError("script %s failed: %s%s" % (argv, r.stdout, r.stderr))
    return r


def registry(root):
    p = pathlib.Path(root) / ".lab" / "tmp" / "appendonly-worktrees.jsonl"
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


class LockTest(unittest.TestCase):
    def setUp(self):
        self.root = scratch_root()
        self.addCleanup(shutil.rmtree, str(self.root), True)

    def test_the_defect_a_concurrent_append_is_erased_by_a_whole_file_rewrite(self):
        # The bead's measurement, reproduced at the level that caused it: read, let someone
        # else append, then write only what we read.
        run_script(self.root, "record", "/a", "--pid", str(os.getpid()))
        before = registry(self.root)
        self.assertEqual([r["path"] for r in before], ["/a"])
        # B appends while A holds its stale copy
        run_script(self.root, "record", "/b", "--pid", str(os.getpid()))
        stale = before[:]                      # what A read, BEFORE B appended
        sys.path.insert(0, str(ROOT / "scripts"))
        import appendonly_worktrees as aw
        os.environ["APPENDONLY_MAIN_ROOT"] = str(self.root)
        aw.write_records(stale)                # the old unrecord/reap write
        self.assertEqual([r["path"] for r in registry(self.root)], ["/a"],
                         "this is the lost update the bead measured")

    def test_a_record_waits_for_the_lock_too(self):
        """The APPEND participates in the lock, not just unrecord/reap.

        Deterministic instead of racy: while this process holds the lock, a recording
        child must not land its line; after the release it must. With the lock removed the
        child appends immediately and this fails -- which is the interleaving that erased a
        live record (B appends between A's read and A's truncating write).
        """
        sys.path.insert(0, str(ROOT / "scripts"))
        import appendonly_worktrees as aw
        os.environ["APPENDONLY_MAIN_ROOT"] = str(self.root)
        env = dict(os.environ, APPENDONLY_MAIN_ROOT=str(self.root))
        proc = None
        with aw.registry_lock():
            proc = subprocess.Popen(
                [sys.executable, str(SCRIPT), "record", "/c", "--pid", str(os.getpid())],
                env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(0.4)
            self.assertEqual(registry(self.root), [],
                             "a record landed while another writer held the lock")
        self.assertEqual(proc.wait(timeout=30), 0)
        self.assertEqual([r["path"] for r in registry(self.root)], ["/c"])

    def test_many_concurrent_records_all_survive(self):
        env = dict(os.environ, APPENDONLY_MAIN_ROOT=str(self.root))
        procs = [subprocess.Popen(
            [sys.executable, str(SCRIPT), "record", "/w%d" % i, "--pid", str(os.getpid())],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for i in range(12)]
        for _ in range(5):
            run_script(self.root, "unrecord", "/never-recorded", check=False)
        for p in procs:
            self.assertEqual(p.wait(timeout=60), 0)
        paths = {r["path"] for r in registry(self.root)}
        self.assertEqual(paths, {"/w%d" % i for i in range(12)},
                         "a concurrent unrecord must not erase live records")

    def test_unrecord_waits_for_a_writer_that_holds_the_lock(self):
        run_script(self.root, "record", "/a", "--pid", str(os.getpid()))
        holder = subprocess.Popen(
            [sys.executable, "-c", (
                "import os, sys, time;"
                "sys.path.insert(0, %r);"
                "import appendonly_worktrees as aw;"
                "os.environ['APPENDONLY_MAIN_ROOT'] = %r;"
                "ctx = aw.registry_lock(); ctx.__enter__();"
                "print('held', flush=True);"
                "time.sleep(0.6);"
                "ctx.__exit__(None, None, None)"
            ) % (str(ROOT / "scripts"), str(self.root))],
            stdout=subprocess.PIPE, text=True)
        self.assertEqual(holder.stdout.readline().strip(), "held")
        t0 = time.time()
        run_script(self.root, "unrecord", "/a")
        elapsed = time.time() - t0
        holder.wait(timeout=30)
        self.assertGreaterEqual(elapsed, 0.3,
                                "unrecord did not wait for the lock holder (%.2fs)" % elapsed)
        self.assertEqual([r["path"] for r in registry(self.root)], [])

    def test_the_rewrite_is_atomic_and_leaves_no_temp_files(self):
        run_script(self.root, "record", "/a", "--pid", str(os.getpid()))
        run_script(self.root, "record", "/b", "--pid", str(os.getpid()))
        run_script(self.root, "unrecord", "/a")
        tmpdir = pathlib.Path(self.root) / ".lab" / "tmp"
        leftovers = [p.name for p in tmpdir.iterdir() if ".tmp." in p.name]
        self.assertEqual(leftovers, [], "a temp file was left behind: %r" % leftovers)
        self.assertEqual([r["path"] for r in registry(self.root)], ["/b"])


if __name__ == "__main__":
    unittest.main()
