"""A row whose run was killed by a SIGNAL is deferred, never a branch verdict (gpu-sim-p3cu).

Measured 2026-11-30: at 18 GiB of 30 GiB used, every ledger row's post-restore run reported
"restored target did not pass (rc=-7)" -- rc=-7 is SIGBUS, i.e. the machine took the child away --
while the same tip's real measurement jobs had just finished exit 0.  The walk reported that as a
row failure, which turns memory pressure into a branch defect; the gate then reported
"MANIFEST FAILED: 14 passed, expected 15" and every bead on the box became unlandable for a reason
that had nothing to do with any branch.

The rule this file pins: a negative rc means SIGNAL, SEGV/ABRT stay real defects, the walk retries
once serially, and an unjudged row is DEFERRED -- its own outcome, never a pass.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_append_only as walk  # noqa: E402


class TestSignalRowsAreDeferred(unittest.TestCase):
    def test_the_infrastructure_set_is_the_machine_not_the_code(self):
        """SIGBUS/KILL/TERM/XCPU are the OS; SEGV and ABRT are the code and must stay row failures."""
        self.assertIn(7, walk.INFRA_SIGNALS)
        self.assertIn(9, walk.INFRA_SIGNALS)
        self.assertIn(15, walk.INFRA_SIGNALS)
        self.assertNotIn(11, walk.INFRA_SIGNALS)   # SIGSEGV: a crash is a defect
        self.assertNotIn(6, walk.INFRA_SIGNALS)    # SIGABRT: the same

    def test_signal_names_are_named(self):
        self.assertEqual(walk.signal_name(7), "SIGBUS")
        self.assertEqual(walk.signal_name(9), "SIGKILL")
        self.assertEqual(walk.signal_name(99), "signal 99")

    def test_a_signal_killed_row_is_reported_as_deferred_not_as_a_failure(self):
        """rc=-7 must not produce the 'restored target did not pass' message the gate read as red."""
        src = (ROOT / "scripts" / "check_append_only.py").read_text()
        idx = src.index('f"ledger row {name!r}: restored target did not pass')
        window = src[max(0, idx - 2500):idx]
        # p3cu B2 moved the classification into _retry_outcome(), which is unit-tested for all
        # three cases (pass/fail/deferred) in tests/test_p3cu_b1_b4.py. This window still has to
        # route the retry through it rather than reading rretry.returncode inline.
        self.assertIn("_retry_outcome(sig, rretry.returncode)", window,
                      "the retry verdict must come from the tested classifier, not an inline test")
        self.assertIn("INFRA_SIGNALS", (ROOT / "scripts" / "check_append_only.py").read_text(),
                      "_retry_outcome must classify on the infrastructure signal set")
        self.assertIn('"DEFERRED (host memory)"', (ROOT / "scripts" / "check_append_only.py").read_text(),
                      "the deferral headline must carry the harness's environmental marker verbatim")
        self.assertIn("DEFERRED_ROWS.append", window,
                      "an unjudged (signal-killed twice) row must be recorded as deferred")


if __name__ == "__main__":
    unittest.main()
