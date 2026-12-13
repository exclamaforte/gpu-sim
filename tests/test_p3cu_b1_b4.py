"""The reviewer's B1-B4 for gpu-sim-p3cu, each pinned by a test that fails if the fix is undone.

B1  measure before blaming: count /dev/shm's gpusim-* segments and their owners, and FAIL (naming
    the leak) when the pressure is this repo's own dead-owner segments -- never "host memory".
B2  the serial retry's SUCCESS path was dead code: a retry that PASSED left the row reported as the
    killed run ('restored target did not pass (rc=-7)').
B3  the mutation run's negative rc read as "the plant bit": a coverage certificate from a run that
    never executed the test.
B4  the third outcome did not survive one layer up: ci_gates.py turned rc=3 into a generic
    "GATE FAIL ..." without naming the deferral, and must never let it read as a pass.
"""
import io
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_append_only as walk  # noqa: E402
import ci_gates  # noqa: E402


class TestB1MeasureBeforeBlaming(unittest.TestCase):
    def test_a_dead_owners_segment_is_reported_as_this_repos_leak(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            dead = 999999
            live = os.getpid()
            Path(d, "gpusim-probe-%d" % dead).write_bytes(b"x" * 64)
            Path(d, "gpusim-probe-%d" % live).write_bytes(b"x" * 32)
            Path(d, "unrelated-name").write_bytes(b"x")
            st = walk._shm_state(d)
            self.assertEqual([e["name"] for e in st["stale"]],
                             ["gpusim-probe-%d" % dead],
                             "only a segment whose owning pid is GONE is a leak")
            self.assertEqual(st["stale_bytes"], 64)
            summary = walk._shm_summary(st)
            self.assertIn("gpusim-probe-%d" % dead, summary)
            self.assertIn("DEAD owner", summary)
            self.assertNotIn("gpusim-probe-%d" % live, summary)
    def test_a_real_producer_name_is_read_by_its_OWNER_pid(self):
        """gpu-sim-ga1b: the names that actually leaked are hex-suffixed run ids.

        experiments/gpu-sim-hqxw/measure.py sets GPUSIM_RUN_ID to hqxw-<tag>-<uuid4 hex10>, and
        the fabric appends the owner when the run id ends in no pid, so the segment is
        gpusim-hqxw-4mib-3e031b9c40-<owner pid>. The owner is the TRAILING pid; the hex tag is a
        tag. The segment is this repo's leak exactly when that owner is gone -- which is the
        state the 17 measured segments were in and the state this parser used to call 'not
        stale', deferring a repo-caused leak to host memory.
        """
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            dead = 999999
            live = os.getpid()
            dead_name = "gpusim-hqxw-4mib-3e031b9c40-%d" % dead
            live_name = "gpusim-hqxw-4mib-3e031b9c40-%d" % live
            Path(d, dead_name).write_bytes(b"x" * 48)
            Path(d, live_name).write_bytes(b"x" * 16)
            st = walk._shm_state(d)
            self.assertEqual([e["name"] for e in st["stale"]], [dead_name],
                             "a hex-suffixed producer name must be read by its owner pid")
            self.assertEqual(st["stale_bytes"], 48)
            self.assertIn("DEAD owner", walk._shm_summary(st))

    def test_every_producer_shape_the_repo_writes_is_readable_by_both_parsers(self):
        """gpu-sim-ga1b: the two parsers and the producer must agree on ONE convention.

        The names below are computed the way src/fakegpu_fabric.c:shm_name() computes them
        (append -<owner> unless the run id already ends in -<pid>) from the run ids this repo
        actually writes. Both the land-gate parser (check_append_only) and the sweeper
        (check_shm_leaks) must read the ONLY pid the name carries -- the owner.

        NOT covered here, and filed as its own bead rather than enshrined: a run id whose suffix
        is all digits (a hex uuid that happens to be numeric) is indistinguishable by shape from
        a pid, so the fabric does not append an owner; the follow-up is the pid_max bound.
        """
        import check_shm_leaks as sweeper
        owner = 4242          # only the NAME is read here; pid liveness is the other arm's job
        shapes = {
            # experiments/gpu-sim-hqxw/measure.py: f"hqxw-{tag}-{uuid.uuid4().hex[:10]}"
            "hqxw-4mib-3e031b9c40": "gpusim-hqxw-4mib-3e031b9c40-%d" % owner,
            # experiments/gpu-sim-pkb/test_pkb.py: "pkb-negtest" (no digits at all)
            "pkb-negtest": "gpusim-pkb-negtest-%d" % owner,
            # m3d.8/*.sh: "dump-$$" / "topo-$$" -- already ends in the launcher's pid
            "dump-4242": "gpusim-dump-4242",
            # caller-supplied RUNID that spells a pid out (m3d.8 run_2rank.sh)
            "3v6d2-4242": "gpusim-3v6d2-4242",
        }
        for run_id, name in shapes.items():
            with self.subTest(run_id=run_id):
                # gpu-sim-a51h: one parser for the tree; the land gate delegates to it.
                self.assertEqual(str(walk.trailing_owner(name)), str(owner))
                self.assertEqual(sweeper.parse_owner(name), owner)

    def test_a_pid_less_name_stays_unknown_for_BOTH_parsers(self):
        """The defensive half: a name with no owner is reported and KEPT, never guessed."""
        import tempfile
        import check_shm_leaks as sweeper
        name = "gpusim-hqxw-4mib-3e031b9c40"     # the shape the old fabric created
        self.assertIsNone(sweeper.parse_owner(name))
        self.assertIsNone(walk.trailing_owner(name))
        with tempfile.TemporaryDirectory() as d:
            Path(d, name).write_bytes(b"x" * 24)
            st = walk._shm_state(d)
            self.assertEqual([e["name"] for e in st["stale"]], [],
                             "an unreadable name is not a licence to call it a leak")
    def test_every_deferral_site_measures_and_fails_on_a_repo_leak(self):
        """Both deferral sites (post-restore and mutation run) must measure /dev/shm first."""
        src = (ROOT / "scripts" / "check_append_only.py").read_text()
        starts = [i for i in range(len(src)) if src.startswith("DEFERRED_ROWS.append", i)]
        self.assertGreaterEqual(len(starts), 2,
                                "expected a deferral site for the post-restore run and one for "
                                "the mutation run")
        for i in starts:
            window = src[max(0, i - 1200):i]
            self.assertIn("_shm_state()", window,
                          "B1: every deferral must be preceded by a measurement of /dev/shm")
            self.assertIn('st["stale"]', window,
                          "B1: a repo-owned leak must be separated from a host condition")
            self.assertIn("gpu-sim-64tp", window,
                          "B1: the failure must name the leak bead")


class TestB2TheRetrySuccessPath(unittest.TestCase):
    def test_a_passing_retry_is_a_pass(self):
        self.assertEqual(walk._retry_outcome(7, 0), "pass",
                         "B2: a retry that PASSED is the row passing, not the killed run")

    def test_a_retry_with_a_real_verdict_is_used(self):
        self.assertEqual(walk._retry_outcome(7, 1), "fail")
        self.assertEqual(walk._retry_outcome(7, 5), "fail")

    def test_a_second_signal_kill_is_deferred(self):
        self.assertEqual(walk._retry_outcome(7, -7), "deferred")
        self.assertEqual(walk._retry_outcome(9, -9), "deferred")

    def test_the_walk_assigns_rrest_on_the_success_path(self):
        src = (ROOT / "scripts" / "check_append_only.py").read_text()
        idx = src.index('_retry_outcome(sig, rretry.returncode) == "pass"')
        window = src[idx:idx + 900]
        self.assertIn("rrest = rretry", window,
                      "B2: the passing branch must assign rrest, or the row dies as the killed run")


class TestB3TheMutationRunIsClassified(unittest.TestCase):
    def test_the_mutation_run_is_guarded_by_the_signal_classification(self):
        src = (ROOT / "scripts" / "check_append_only.py").read_text()
        idx = src.index("msig = -rmut.returncode")
        window = src[idx:idx + 1600]
        self.assertIn("INFRA_SIGNALS", window,
                      "B3: a mutation run killed by a signal must not reach non_assertion_failure")
        self.assertIn("DEFERRED_ROWS.append", window,
                      "B3: a mutation run killed twice must defer the row, never certify a bite")
        self.assertIn("gpu-sim-64tp", window,
                      "B3: a repo-owned leak must FAIL the row and name the leak")


class TestB4TheThirdOutcomeUpOneLayer(unittest.TestCase):
    def test_rc_3_is_named_a_deferral_and_is_not_a_pass(self):
        class FakeProc:
            def __init__(self):
                self.stdout = io.StringIO("")
                self.returncode = 3
            def wait(self, timeout=None):
                return 3
            def kill(self):
                pass

        real_popen = ci_gates.subprocess.Popen
        ci_gates.subprocess.Popen = lambda *a, **k: FakeProc()
        try:
            buf = io.StringIO()
            real_out = sys.stdout
            sys.stdout = buf
            try:
                rc = ci_gates.main()
            finally:
                sys.stdout = real_out
        finally:
            ci_gates.subprocess.Popen = real_popen
        out = buf.getvalue()
        self.assertEqual(rc, 1, "B4: at land a deferral counts as a failure, never a pass")
        self.assertIn("GATE DEFERRED (NOT a pass)", out)
        self.assertIn("counts as GATE FAIL", out)

    def test_gatesh_does_not_claim_a_classifier_it_never_tested(self):
        src = (ROOT / "scripts" / "gate.sh").read_text()
        self.assertNotIn("the pre-submit's environmental classifier,", src,
                         "B4: gate.sh used to claim a mechanism nobody measured")
        self.assertIn("gpu-sim-p3cu B4", src)


if __name__ == "__main__":
    unittest.main()
