#!/usr/bin/env python3
"""The record's claims must stay claims about the MEASUREMENT (gpu-sim-21no).

Every arm drives the derivation that WRITES metrics.json (experiments/gpu-sim-21no/gen_metrics.py) and asserts
its verdict, because a reader is misled at the derivation, not at the table: by dropping the target from the
criterion, by reading the repetition sweep off the timed region instead of the marginal work, by calling a
through-origin ratio "the least-squares crossing", or by claiming linearity over points that sit inside the
floor's own jitter.

The record deliberately does NOT choose a multiplier: the A/B decision and the 56-cell re-run belong to a
separate PI-scoped bead, so nothing here asserts an admission count or a chosen m.

Rows:
  21no_target_dropped            criterion loses the 40 us target (the first point above the floor masquerades)
  21no_repeats_ratio_from_region flatness measured on region time (the region grows 16x with m)
  21no_independence_wrong_ref    the independence check compares against the wrong pass count
  21no_fit_all_points            the linear fit swallows the three points inside the floor noise
  21no_estimator_factor_one      the qfgy contract's MAD->sigma factor becomes 1.0
"""
import ast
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
    def test_the_first_measured_point_over_the_target_is_named_and_is_the_first(self):
        """The bead's 40 us target must still select the reported point.

        Not the largest, not the cheapest point above the noise threshold: a record that quietly drops the
        target reports 8 passes (8.99 us), a cell still inside the floor's own jitter.
        """
        M = _module()
        doc = M.build()
        target = doc["target_us"]
        first = doc["first_measured_point_over_target"]
        under = doc["last_measured_point_under_target"]
        self.assertGreaterEqual(first["kernel_us"], target,
                                "the named point must clear the 40 us target")
        self.assertLess(under["kernel_us"], target,
                        "the point below it must be BELOW the target, or it is not the first crossing")
        above_but_earlier = [p for p in doc["passes_sweep"]["small"]
                             if p["passes"] < first["passes"] and p["kernel_us"] >= target]
        self.assertEqual(above_but_earlier, [], "a smaller pass count already cleared the target")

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
        # the comparison must be against the SAME pass count: a reference taken at another K would make the
        # agreement meaningless while still printing "within 5%" if the two happened to be close
        same_k = [p for p in doc["passes_sweep"]["small"] if p["passes"] == indep["passes"]]
        self.assertEqual(len(same_k), 1, "the independence reference must be a measured one-dispatch point")
        self.assertAlmostEqual(indep["kernel_us_at_one_dispatch"], same_k[0]["kernel_us"], places=6,
                               msg="the independence check compares against a different pass count")

    def test_the_linear_claim_is_bounded_to_its_range_and_carries_its_residuals(self):
        """The reviewer's item: 'linear' is only visible at K >= 8, so the fit must say its range and how far
        the points fall from the line -- and a fit that swallows the three noise points must fail here."""
        M = _module()
        doc = M.build()
        fit = doc["passes_sweep"]["linear_fit"]
        self.assertIn(">= 8", fit["range"], "the claim must name the range where linearity is visible")
        fit_ks = [p["passes"] for p in fit["points"]]
        self.assertEqual(fit_ks, [k for k in (8, 16, 32, 64) if k in fit_ks],
                         "the fit points must be the measured pass counts at or above the range")
        self.assertTrue(all(k >= 8 for k in fit_ks))
        for p in fit["points"]:
            with self.subTest(k=p["passes"]):
                expected = round(p["kernel_us"] - (fit["intercept_us"] + fit["us_per_pass_small"] * p["passes"]), 4)
                self.assertAlmostEqual(p["residual_us"], expected, places=3,
                                       msg="the residual is not the point's distance from the reported line")
        worst = max(abs(p["residual_us"]) for p in fit["points"])
        self.assertAlmostEqual(fit["max_abs_residual_us"], worst, places=6,
                               msg="max_abs_residual_us does not describe the points it reports")
        self.assertLess(fit["max_abs_residual_us"], 0.5 * fit["us_per_pass_small"],
                        "the line does not track the measured points closely enough to call the growth linear")

    def test_the_crossing_is_the_least_squares_line_not_target_over_slope(self):
        """The reviewer's item: 'least-squares crossing 30.8' was target/slope, i.e. a through-origin ratio.
        The record must report the line's OWN crossing and must not label the other one as it."""
        M = _module()
        doc = M.build()
        fit, cross = doc["passes_sweep"]["linear_fit"], doc["crossing"]
        expected = round((cross["needs_us"] - fit["intercept_us"]) / fit["us_per_pass_small"], 1)
        self.assertAlmostEqual(cross["least_squares_line_k"], expected, places=1,
                               msg="the reported crossing is not (target - intercept)/slope")
        through_origin = round(cross["needs_us"] / fit["us_per_pass_small"], 1)
        self.assertAlmostEqual(cross["through_origin_k"], through_origin, places=1)
        self.assertNotAlmostEqual(cross["least_squares_line_k"], cross["through_origin_k"], places=1,
                                  msg="the two crossings are being conflated; the report must tell them apart")

    def test_the_provenance_is_computed_and_the_absent_case_is_reachable(self):
        """PI ruling (iii): the contract arm must DISTINGUISH the absent case.

        Before this arm the record's factor and the arm's expectation were the same literal, so the arm could
        not fail. Both states are driven here with stub modules through the generator's own seam: a module
        WITHOUT the function must produce the contract-constant provenance, and a module WITH it must be
        CALLED and must yield that function's factor (the stub's 3.0, not 1.4826).
        """
        import tempfile
        M = _module()
        absent = Path(tempfile.mkdtemp(prefix="21no-absent-")) / "measure.py"
        absent.write_text("def something_else():\n    return None\n")
        factor, prov = M.qfgy_estimator(absent)
        self.assertEqual(factor, M.CONTRACT_FACTOR,
                         "with no estimator in the tree the typed contract constant is what must be used")
        self.assertTrue(prov.startswith("contract-constant:"), prov)
        self.assertIn("does not exist", prov, "the provenance must SAY the function is absent")
        self.assertIn("NOT the gpu-sim-qfgy estimator", prov)

        present = Path(tempfile.mkdtemp(prefix="21no-present-")) / "measure.py"
        present.write_text("def robust_sigma_us(trials):\n    return 6000.0\n")   # 3.0 after /2000
        factor, prov = M.qfgy_estimator(present)
        self.assertEqual(factor, 3.0, "the present estimator must be CALLED and its value used")
        self.assertTrue(prov.startswith("called:"), prov)
        self.assertIn("robust_sigma_us", prov)

    def test_if_the_tree_defines_the_estimator_the_record_must_call_it(self):
        """PI ruling (iv): the FUTURE-FACING arm -- a copy is legal only while the dependency is absent.

        experiments/gpu-sim-8zqr/measure.py is inspected AT THIS COMMIT: if it defines robust_sigma_us, this
        record must have called it (provenance 'called:') and the factor must be that function's; if it does
        not, the record must say so. Written this way the arm flips from pass to FAIL by itself when
        gpu-sim-qfgy lands, which is the point: the test, not a reviewer's memory, enforces the import.
        """
        M = _module()
        doc = M.build()
        tree_measure = M.MEASURE_PATH
        # AST, not a substring: a mention in a docstring or a comment is not a definition,
        # and a definition this arm fails to see would let the record keep claiming the
        # constant after qfgy lands -- which is exactly the drift the arm exists to catch.
        defines = False
        if tree_measure.is_file():
            try:
                _tree = ast.parse(tree_measure.read_text())
                defines = any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                              and n.name == "robust_sigma_us" for n in ast.walk(_tree))
            except SyntaxError:
                defines = False
        source = doc["estimator"]["source"]
        if defines:
            self.assertTrue(source.startswith("called:"),
                            "this tree DOES define robust_sigma_us, so the record must call it and say so; "
                            "it says %r" % source[:120])
            self.assertAlmostEqual(doc["estimator"]["factor"], M.qfgy_estimator()[0], places=6,
                                   msg="the record's factor is not what the tree's estimator returns")
        else:
            self.assertTrue(source.startswith("contract-constant:"),
                            "this tree does NOT define robust_sigma_us, so the record must say it uses the "
                            "contract constant; it says %r" % source[:120])
            self.assertIn("does not exist", source)

    def test_the_threshold_is_the_factor_times_the_mad_of_the_seven_medians(self):
        """The number the threshold is built from, recomputed here from the rows (not from the record)."""
        import json
        import statistics
        M = _module()
        doc = M.build()
        rows = [json.loads(l) for l in (ART / "rows_inner.jsonl").read_text().splitlines() if l.strip()]
        empties = [r["empty_ms"] * 1000.0 for r in rows if r["cell"] == "small" and r["dispatches"] == 1]
        self.assertEqual(len(empties), 7, "the sigma's sample is the 7 filtered small-cell empty medians")
        med = statistics.median(empties)
        sigma = round(doc["estimator"]["factor"] * statistics.median([abs(x - med) for x in empties]), 4)
        self.assertAlmostEqual(doc["sigma_us"], sigma, places=4)
        self.assertAlmostEqual(doc["threshold_us"], round(5.0 * sigma, 3), places=3)

if __name__ == "__main__":
    unittest.main()
