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
