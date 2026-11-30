"""A stage the machine prevented is DEFERRED, not a red gate and not a pass (gpu-sim-p3cu).

Before this, the append-only stage's own message -- "DEFERRED (host memory): 3 ledger row(s) killed
by a signal ... NOT judged" -- was buried inside

    MANIFEST FAILED: 14 passed, expected 15

which reads as a branch red. The gate now has a third outcome for hard stages: a checker exiting 3
is reported DEFERRED, counted apart from pass and fail, the declaration check accepts
pass+deferred == declared, and the gate ends with "GATE DEFERRED (not a pass)" and exit 3.
"""
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "scripts" / "gate.sh"


class TestGateDeferredOutcome(unittest.TestCase):
    def test_the_gate_recognises_a_deferred_stage(self):
        src = GATE.read_text()
        self.assertIn('"$stage_rc" -eq 3', src,
                      "run_hard must branch on the checker's deferred exit code")
        self.assertIn("DEFERRED_STAGES", src)
        self.assertIn("GATE DEFERRED: $deferred stage(s)", src)

    def test_a_deferred_stage_is_counted_apart_from_pass_and_fail(self):
        src = GATE.read_text()
        self.assertIn('pass + deferred)) -eq "${#DECLARED[@]}"', src,
                      "the declaration check must accept pass+deferred, and only with deferred > 0")
        self.assertIn('if [ "$deferred" -gt 0 ]; then', src)

    def test_the_gate_never_says_ok_when_something_was_deferred(self):
        src = GATE.read_text()
        idx = src.index('if [ "$deferred" -gt 0 ]; then\n  # Exit 3')
        window = src[idx:idx + 400]
        self.assertIn("GATE DEFERRED (not a pass)", window)
        self.assertIn("exit 3", window)

    def test_a_real_failure_still_fails_the_gate(self):
        """Deferred must not become a way to pass: a non-zero, non-3 stage is still a FAIL."""
        src = GATE.read_text()
        self.assertIn("manifest_fail=1", src)
        # the FAILED list still exits 1, before any deferred reporting
        failed_line = "printf 'FAILED: %s\\n' \"${FAILED[*]}\""
        self.assertLess(src.index(failed_line), src.index("GATE DEFERRED (not a pass)"))


if __name__ == "__main__":
    unittest.main()
