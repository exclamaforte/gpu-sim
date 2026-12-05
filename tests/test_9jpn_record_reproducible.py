"""gpu-sim-9jpn: the record is GENERATED from this tree, not hand-written.

The fix this bead carries lives in the harness (its own branch, its own tests); what this repo owns is the
record, and a record nobody can regenerate is a claim.  This binds that: run the artifact's own generator and
the result must equal the committed bytes.
"""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments" / "gpu-sim-9jpn"


class RecordReproducibleTest(unittest.TestCase):
    def test_the_committed_record_is_what_the_generator_produces(self):
        before = (EXP / "metrics.json").read_bytes()
        try:
            r = subprocess.run([sys.executable, "gen_metrics.py"], cwd=str(EXP),
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            after = (EXP / "metrics.json").read_bytes()
            self.assertEqual(before, after,
                             "the committed record is not what gen_metrics.py produces from this tree")
        finally:
            (EXP / "metrics.json").write_bytes(before)


if __name__ == "__main__":
    unittest.main()
