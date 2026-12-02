#!/usr/bin/env python3
"""The record's two claims must stay claims about the MEASUREMENT (gpu-sim-21no).

Both arms drive the derivation that WRITES metrics.json (experiments/gpu-sim-21no/gen_metrics.py) and assert
its verdict, because the bead's question is a decision: which multiplier lifts a cell clear of the floor. The
derivation is where a reader would be misled -- by dropping the target from the criterion, or by measuring the
repetition sweep with the timed region instead of the marginal work (the region grows 16x with m; the work
under the floor does not).

Rows:
  qfgy-style plant  21no_target_dropped          (criterion loses the 40 us target -> k* collapses to 8)
                    21no_repeats_ratio_from_region (flatness measured on region time -> arm 2 dies)
"""
import importlib.util
import unittest
from pathlib import Path

ART = Path(__file__).resolve().parents[1] / "experiments" / "gpu-sim-21no"


def _module():
    spec = importlib.util.spec_from_file_location("gen_metrics_21no", ART / "gen_metrics.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class GpuSim21noMultiplierTest(unittest.TestCase):
    def test_the_multiplier_is_the_first_measured_pass_count_over_the_target(self):
        """k* must be the SMALLEST measured pass count that clears the bead's 40 us target.

        Not the largest, not the cheapest point above the noise threshold: the bead asks for the multiplier
        that lifts the smallest cell clear of the floor, and a record that quietly drops the 40 us target
        reports 8 passes (8.99 us) -- a cell still inside the floor's own jitter.
        """
        M = _module()
        doc = M.build()
        target = doc["target_us"]
        self.assertGreaterEqual(doc["k_star_kernel_us"], target,
                                "k* must be a pass count whose measured work clears the target")
        self.assertLess(doc["k_below_for_scale"]["kernel_us"], target,
                        "the point below k* must be BELOW the target, or k* is not the first crossing")
        below = [p for p in doc["passes_sweep"]["small"]
                 if p["passes"] < doc["k_star"] and p["kernel_us"] >= target]
        self.assertEqual(below, [], "k* is not the smallest qualifying pass count")

    def test_repeating_the_dispatch_does_not_raise_the_marginal_work(self):
        """The half of option B that does NOT work, asserted as a verdict about the record.

        The timed REGION grows by the repetition count -- that is arithmetic, not a finding. What must not
        grow is the marginal work, and the record must say so from the marginal column, not the region one.
        """
        M = _module()
        doc = M.build()
        self.assertTrue(doc["repeats_sweep"]["flat_within_2x"],
                        "the record must state that repetition left the marginal work flat")
        for cell, v in doc["repeats_sweep"]["per_cell"].items():
            with self.subTest(cell=cell):
                self.assertLess(v["ratio_max_over_m1"], 2.0)
                self.assertGreater(v["region_ms_at_max_m"], v["region_ms_at_m1"] * v["max_m"] * 0.5,
                                   "the region must actually lengthen with m, or the sweep measured nothing")

    def test_the_region_length_does_not_change_the_marginal_work(self):
        """The independence check: the same pass count with 8 dispatches per region must agree within 5%."""
        M = _module()
        doc = M.build()
        indep = doc["independence_of_region_length"]
        self.assertTrue(indep["within_5pct"],
                        "K=%s with %s dispatches gave %.3f us against %.3f us at one dispatch"
                        % (indep["passes"], indep["dispatches"], indep["kernel_us"] or 0.0,
                           indep["kernel_us_at_one_dispatch"] or 0.0))


if __name__ == "__main__":
    unittest.main()
