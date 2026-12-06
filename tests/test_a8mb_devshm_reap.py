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

    def test_a_transport_segment_with_no_owner_is_a_candidate(self):
        """fgcoll_<kind>_n... carries no pid at all (src/fakegpu_transport.c:185), so only the maps scan can
        speak for it: with nobody mapping it, an old one is an orphan and must be collectible."""
        name = "fgcoll_p2p_n2s4096_c8_d1_o0_k1"
        _seg(self.shm, name, age_min=60 * 24)
        _proc(self.proc, 1212)
        res = reap.scan(self.shm, self.proc, older_than_min=15)
        self.assertEqual([r["name"] for r in res["candidates"]], [name])


class OneParserTest(unittest.TestCase):
    """One name parser, three tools (gpu-sim-a8mb). Before scripts/shm_names.py existed, check_shm_leaks.py,
    shm_preflight.py and reap_devshm.py each carried their own regex; these arms fail if any of them drifts again.
    """

    @classmethod
    def setUpClass(cls):
        def load(modname, rel):
            spec = importlib.util.spec_from_file_location(modname, REPO / rel)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        cls.names = load("shm_names_under_test", "scripts/shm_names.py")
        cls.leaks = load("check_shm_leaks_under_test", "scripts/check_shm_leaks.py")
        cls.preflight = load("shm_preflight_under_test", "scripts/shm_preflight.py")

    def test_a_trailing_pid_is_read_the_same_way_everywhere(self):
        name = "gpusim-3v6d2-%d" % os.getpid()
        self.assertEqual(self.names.trailing_owner(name), os.getpid())
        self.assertEqual(self.leaks.parse_owner(name), os.getpid())
        self.assertEqual(reap.embedded_pids(name), [os.getpid()])

    def test_a_corpus_pid_is_read_the_same_way_everywhere(self):
        name = "gpusim-corpus-%d-0-d00dfeed" % os.getpid()
        self.assertEqual(self.names.corpus_owner(name), os.getpid())
        self.assertEqual(self.preflight._pid_from_name(name), os.getpid())
        self.assertEqual(reap.embedded_pids(name), [os.getpid()])

    def test_a_name_with_no_pid_claims_nobody(self):
        for name in ("gpusim-hqxw-4mib", "gpusim-t1048576", "fgcoll_p2p_n2s4096_c8_d1_o0_k1"):
            self.assertEqual(self.names.owners_in_name(name), [], name)
            self.assertIsNone(self.leaks.parse_owner(name), name)
            self.assertIsNone(self.preflight._pid_from_name(name), name)

    def test_an_all_digit_hex_tail_above_pid_max_is_not_an_owner(self):
        """gpu-sim-a51h: a uuid-hex slice can be ALL DIGITS, so it parses as a number -- and a reader that
        believes it calls a live, unrelated process the segment's owner (keeps a leak, or worse, reaps a live
        one). Both readers must agree it is NOT an owner. 9999999 is the discriminating case: above pid_max
        (4194304) but below the 0x7FFFFFFF bound parse_owner used to carry, so only a pid_max reader passes."""
        discriminating, huge = "9999999", "99999999999"
        self.assertGreater(int(discriminating), self.names.pid_max())
        self.assertLess(int(discriminating), 0x7FFFFFFF)
        for tail in (discriminating, huge):
            name = "gpusim-hqxw-4mib-%s" % tail
            self.assertIsNone(self.names.trailing_owner(name), name)
            self.assertIsNone(self.leaks.parse_owner(name), name)
            self.assertEqual(reap.embedded_pids(name), [], name)

    def test_a_segment_whose_owner_refuses_the_probe_is_not_reclaimed(self):
        """EPERM means ALIVE. pid 1 is the real case: it exists and an unprivileged process may not signal it, so
        the liveness probe answers EPERM, not "no such process". The preflight used to catch bare OSError and
        call that death, which deletes a running root-owned job's segment -- the failure this whole sweep exists
        to avoid.

        Deliberately no stubbed probe here: a fake EPERM would prove only that the stub worked. If this box ever
        runs the test as root the probe succeeds, the pid is still alive, and the arm holds either way.
        """
        self.assertTrue(self.names.pid_alive(1), "EPERM was read as death")
        with tempfile.TemporaryDirectory() as td:
            seg = Path(td) / "gpusim-corpus-1-0-c0ffee00"
            seg.write_bytes(b"x")
            self.assertEqual(self.preflight.reclaim(td), [],
                             "the preflight deleted a segment whose owner it could not probe")
            self.assertTrue(seg.exists())


if __name__ == "__main__":
    unittest.main()
