#!/usr/bin/env python3
"""gpu-sim-a8mb: the orphan sweep must reclaim a dead run's segments and NEVER a live one.

Every arm builds a fake /dev/shm and a fake /proc, so nothing here touches the real tmpfs or depends on what
happens to be running on the box.
"""
import importlib.util
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reap_devshm", REPO / "scripts" / "reap_devshm.py")
reap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reap)


def _seg(root, name, age_min=60, size=4096):
    p = root / name
    p.write_bytes(b"x" * size)
    t = time.time() - age_min * 60
    os.utime(p, (t, t))
    return p


def _proc(root, pid, maps_text=None):
    d = root / str(pid)
    d.mkdir(parents=True, exist_ok=True)
    (d / "maps").write_text(maps_text or "")
    return d


class ReapTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.shm = Path(self._tmp.name) / "shm"
        self.proc = Path(self._tmp.name) / "proc"
        self.shm.mkdir()
        self.proc.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def test_an_orphaned_segment_is_reclaimed(self):
        _seg(self.shm, "gpusim-3v6d2-abc123")
        _proc(self.proc, 1111)
        res = reap.scan(self.shm, self.proc, older_than_min=15)
        self.assertEqual([r["name"] for r in res["candidates"]], ["gpusim-3v6d2-abc123"])
        rc = reap.main(["--shm-dir", str(self.shm), "--proc-dir", str(self.proc), "--apply"])
        self.assertEqual(rc, 0)
        self.assertFalse((self.shm / "gpusim-3v6d2-abc123").exists())

    def test_a_mapped_segment_is_never_reclaimed(self):
        p = _seg(self.shm, "gpusim-shared-contention-test")
        _proc(self.proc, 2222, maps_text="7f00-7f01 rw-s 00:01 123 %s\n" % p)
        res = reap.scan(self.shm, self.proc, older_than_min=15)
        self.assertEqual(res["candidates"], [])
        self.assertIn("mapped by pid(s) 2222", res["kept"][0]["reason"])
        reap.main(["--shm-dir", str(self.shm), "--proc-dir", str(self.proc), "--apply"])
        self.assertTrue(p.exists(), "a LIVE segment was unlinked underneath its owner")

    def test_a_foreign_name_is_never_touched(self):
        p = _seg(self.shm, "pulse-shm-1234")
        _seg(self.shm, "gpusim-dead-one")
        _proc(self.proc, 3333)
        res = reap.scan(self.shm, self.proc, older_than_min=15)
        self.assertEqual([r["name"] for r in res["ignored"]], ["pulse-shm-1234"])
        reap.main(["--shm-dir", str(self.shm), "--proc-dir", str(self.proc), "--apply"])
        self.assertTrue(p.exists(), "a segment this repo did not create was removed")
        self.assertFalse((self.shm / "gpusim-dead-one").exists())

    def test_a_corpus_name_with_a_live_pid_is_kept(self):
        p = _seg(self.shm, "gpusim-corpus-4444-0-d00dfeed")
        _proc(self.proc, 4444)                       # the owner is alive, even though nothing maps it yet
        res = reap.scan(self.shm, self.proc, older_than_min=15)
        self.assertEqual(res["candidates"], [])
        self.assertIn("name claims live pid(s) 4444", res["kept"][0]["reason"])
        reap.main(["--shm-dir", str(self.shm), "--proc-dir", str(self.proc), "--apply"])
        self.assertTrue(p.exists())

    def test_a_corpus_name_with_a_dead_pid_is_reclaimed(self):
        _seg(self.shm, "gpusim-corpus-5555-0-c0ffee00")
        _proc(self.proc, 6666)                       # 5555 is not running
        res = reap.scan(self.shm, self.proc, older_than_min=15)
        self.assertEqual([r["name"] for r in res["candidates"]], ["gpusim-corpus-5555-0-c0ffee00"])

    def test_a_young_segment_is_kept(self):
        """A run that just started may not have mapped its segment yet; age is the second guard."""
        _seg(self.shm, "gpusim-fresh", age_min=1)
        _proc(self.proc, 7777)
        res = reap.scan(self.shm, self.proc, older_than_min=15)
        self.assertEqual(res["candidates"], [])
        self.assertIn("younger than", res["kept"][0]["reason"])

    def test_the_size_named_segments_are_reclaimable_when_nobody_owns_them(self):
        """The bead's own test case: gpusim-hqxw-4mib and friends carry no pid, so only the maps scan can
        exonerate them -- with no owner they must be collected."""
        for name in ("gpusim-hqxw-4mib", "gpusim-hqxw-8388608", "gpusim-t1048576"):
            _seg(self.shm, name, age_min=60 * 24)
        _proc(self.proc, 8888)
        res = reap.scan(self.shm, self.proc, older_than_min=15)
        self.assertEqual(len(res["candidates"]), 3)

    def test_dry_run_unlinks_nothing(self):
        p = _seg(self.shm, "gpusim-dry")
        _proc(self.proc, 9999)
        rc = reap.main(["--shm-dir", str(self.shm), "--proc-dir", str(self.proc)])
        self.assertEqual(rc, 0)
        self.assertTrue(p.exists(), "the default run removed a segment")

    def test_the_report_counts_bytes(self):
        _seg(self.shm, "gpusim-big", size=2 * 1024 * 1024)
        _proc(self.proc, 1234)
        res = reap.scan(self.shm, self.proc, older_than_min=15)
        self.assertEqual(res["stale_bytes"], 2 * 1024 * 1024)
        # GiB is rounded to 2dp for humans; 2 MiB is legitimately 0.0 GiB, so assert the exact field above
        # and only that the human field is a float here.
        self.assertIsInstance(res["stale_bytes_gib"], float)


if __name__ == "__main__":
    unittest.main()
