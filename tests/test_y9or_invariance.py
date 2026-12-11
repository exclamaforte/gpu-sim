"""gpu-sim-y9or: 7q3w clause 3's receipt, RECOMPUTED from the record.

The bead's claim is that the modelled collective time is INVARIANT to a real
wall-clock perturbation.  A record that merely carries `"invariant": true` proves
nothing, so metrics.json also carries the ten run pairs, and this file recomputes
the claim:

  * the ten runs (five idle, five loaded) share ONE modelled value -- set size 1,
    not "close";
  * the headline `modelled_s` is that value (the number the FINDING quotes is the
    number the runs show);
  * both controls are ASSERTIONS WITH BOUNDS -- a control that cannot fail is not
    a control;
  * the record does not smuggle host observations in: wall/calibration SECONDS
    differ on every run and must not be in the committed bytes.

`test_a_moved_number_is_detected` is the negative arm of the predicate itself: it
perturbs one run the way a host-clock read would and requires the set to split.
"""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments" / "gpu-sim-y9or"
RECORD = EXP / "metrics.json"


def modelled_values(runs):
    """The independence predicate: the distinct modelled (predicted, enforced) pairs."""
    return {(r["predicted_s"], r["enforced_s"]) for r in runs}


class LoadInvarianceTest(unittest.TestCase):
    def setUp(self):
        self.record = json.loads(RECORD.read_text())
        self.runs = self.record["runs"]

    def test_the_ten_runs_share_one_modelled_value(self):
        self.assertEqual(len(self.runs), 10)
        self.assertEqual(modelled_values(self.runs), {(
            self.runs[0]["predicted_s"], self.runs[0]["enforced_s"])},
            "the modelled time MOVED across runs")
        # the claim is about the LOADED arm: it must actually be in the set
        self.assertEqual({r["arm"] for r in self.runs}, {"idle", "loaded"})
        self.assertTrue(all(r["rc"] == 0 for r in self.runs))

    def test_a_moved_number_is_detected(self):
        runs = [dict(r) for r in self.runs]
        runs[0]["enforced_s"] = float(runs[0]["enforced_s"]) + 1e-9
        self.assertEqual(len(modelled_values(runs)), 2,
                         "the predicate cannot tell a moved model from an invariant one")

    def test_the_headline_number_is_the_runs_number(self):
        self.assertEqual({r["enforced_s"] for r in self.runs},
                         {self.record["modelled_s"]})
        self.assertAlmostEqual(self.record["modelled_us"],
                               self.record["modelled_s"] * 1e6, places=4)

    def test_both_controls_are_assertions_with_bounds(self):
        wall = self.record["wall_control"]
        cpu = self.record["cpu_load_control"]
        self.assertTrue(wall["passed"])
        self.assertTrue(cpu["passed"])
        wall_bound = float(re.search(r">= ([0-9.]+)x", wall["assertion"]).group(1))
        cpu_bound = float(re.search(r">= ([0-9.]+)x", cpu["assertion"]).group(1))
        self.assertGreaterEqual(wall_bound, 1.5)
        self.assertGreaterEqual(cpu_bound, 2.0)

    def test_the_seconds_are_not_in_the_record(self):
        blob = json.dumps(self.record)
        for stolen in ("wall_idle_s", "wall_loaded_s", "calibration_idle_s",
                       "calibration_loaded_s"):
            self.assertNotIn(stolen, blob,
                             "a host observation was committed into the record")

    def test_the_finding_states_the_clause(self):
        finding = self.record["finding"]
        self.assertIn("clause 3", finding)
        self.assertIn("independent of the wall clock", finding)
        self.assertIn("1835", finding)


if __name__ == "__main__":
    unittest.main()
