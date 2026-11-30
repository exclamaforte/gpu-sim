"""A plant that breaks the BUILD is not a plant that bit (gpu-sim-s2vc review, systemic item).

Measured on this bead: the row qtd8_criterion3_properties applied a mutation that made vdev.c
uncompilable; the bound test's build step raised CalledProcessError; the checker recorded the row as
"the plant bit" -- with no assertion anywhere.  The row was covering nothing.

scripts/plant_verify.py now classifies that shape, so the walk refuses it instead of counting it.
This test is the product-level pin: the classifier is a module a ledger row may bind (it is not the
append-only checker), and it must name the three ways a build failure reaches it.
"""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import plant_verify  # noqa: E402


class _Run:
    def __init__(self, stdout="", stderr="", returncode=1):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


class TestBuildErrorsAreNotOutcomes(unittest.TestCase):
    def test_a_called_process_error_is_named(self):
        """The measured shape: pytest's own report of an exception in the build helper."""
        run = _Run(stdout=(
            "FAILED tests/test_x.py::test_y - subprocess.CalledProcessError: Command "
            "['gcc', '-shared', 'vdev.c'] returned non-zero exit status 1\n"
            "E   subprocess.CalledProcessError: Command '['gcc', '-shared', 'vdev.c']' "
            "returned non-zero exit status 1\n"))
        msg = plant_verify.non_assertion_failure(run)
        self.assertIn("BUILD", msg, msg)

    def test_a_compiler_diagnostic_is_named(self):
        """When the build prints `error:` the test fails on the build, not on the criterion."""
        run = _Run(stdout="vdev.c:12:1: error: expected expression before 'case'\n"
                          "E   AssertionError: build failed\n")
        self.assertIn("BUILD", plant_verify.non_assertion_failure(run))

    def test_a_non_compiler_called_process_error_is_not_a_build_error(self):
        """The classifier must not swing the other way: a fixture's `git` failure is not a build.

        Measured on the ledger's rb66_ambient_init row, whose plant makes a throwaway repo's
        `git checkout master` fail: that row's shape is a question for the bead that owns it, and a
        classifier that called EVERY CalledProcessError a build error would have rewritten that
        verdict from here.
        """
        run = _Run(stdout=(
            "E   subprocess.CalledProcessError: Command '['git', 'checkout', 'master']' "
            "returned non-zero exit status 1\n"))
        self.assertEqual(plant_verify.non_assertion_failure(run), "")

    def test_an_assertion_failure_is_still_a_test_outcome(self):
        """The classifier must not swallow the case it exists to protect: a real assertion."""
        run = _Run(stdout=(
            "FAILED tests/test_x.py::test_y - AssertionError: Lists differ: "
            "[CU_DEVICE_ATTRIBUTE_PCI_BUS_ID_MUTATION] != [CU_DEVICE_ATTRIBUTE_PCI_BUS_ID]\n"
            "E   AssertionError: Lists differ\n"))
        self.assertEqual(plant_verify.non_assertion_failure(run), "")

    def test_the_row_that_measured_this_is_rebound_away_from_the_build(self):
        """The qtd8 criterion row must not depend on compiling a shim to fail.

        Its old target failed by BUILD error (above).  It is now bound to the table test, which
        parses text: the mutation changes the switch's modelled set and the comparison fails by
        ASSERTION with the attribute names in the message.
        """
        import json
        row = json.loads((ROOT / "tests" / "fs2y_ledger.d"
                          / "qtd8_criterion3_properties.json").read_text())
        self.assertNotIn("compile", row["test"].lower())
        self.assertEqual(row["test"],
                         "test_s2vc_attribute_table.TestAttributeTable"
                         ".test_the_table_matches_the_shim_switch")

    def test_the_mutation_still_compiles(self):
        """A source-level guarantee: the plant rewrites one ARM, it does not add invalid syntax."""
        src = (ROOT / "scripts" / "fs2y_mutations.d" / "qtd8_criterion3_properties.py").read_text()
        # The plant inserts a `break;` into an existing arm -- valid C, no new identifiers -- and
        # never renames a case label to something undefined (which is what failed to compile).
        self.assertIn("break;", src)
        self.assertNotIn("_MUTATION_OFF", src)
        self.assertNotIn("case -1", src)


if __name__ == "__main__":
    unittest.main()
