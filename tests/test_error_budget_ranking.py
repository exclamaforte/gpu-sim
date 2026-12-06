"""Guard the error-budget ranking (gpu-sim-hd5u).

The ranking column (fraction_one_sided) is the decision input for the wv2
measurement program. check_docs_model_numbers.py only re-runs the script and
embeds its output, so a wrong sort key propagates into facts and doc together
and that check still passes. This test pins the anchors and the top row so a
regression in the sort key fails presubmit.
"""
import pytest
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import error_budget


def _row(ranked, param, verdict):
    for r in ranked:
        if r["parameter"] == param and r["affected_verdict"] == verdict:
            return r
    raise AssertionError(f"no row for {param} / {verdict}")


class TestErrorBudgetRanking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import signal
        def _timeout(signum, frame):
            raise TimeoutError("error_budget.compute() exceeded 300s wall clock")
        old_handler = signal.signal(signal.SIGALRM, _timeout)
        signal.alarm(300)
        try:
            cls.ranked, cls.unranked, cls.result = error_budget.compute()
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

    def test_top_row(self):
        self.assertEqual(self.ranked[0]["parameter"], "term_scale_pp")
        self.assertEqual(self.ranked[0]["affected_verdict"], "N16_seq32768")

    def test_cp_n8_both_crossings(self):
        r = _row(self.ranked, "term_scale_cp", "N8_winner")
        self.assertAlmostEqual(r["flip_down"], 0.541452, places=5)
        self.assertAlmostEqual(r["flip_up"], 1.524446, places=5)

    def test_pp_n8_anchor(self):
        r = _row(self.ranked, "term_scale_pp", "N8_winner")
        self.assertAlmostEqual(r["flip_value"], 0.825536, places=5)

    def test_microbatch_anchor(self):
        r = _row(self.ranked, "microbatch_factor", "N8_winner")
        self.assertAlmostEqual(r["flip_value"], 1.416498, places=5)

    def test_cp_n16_anchor(self):
        r = _row(self.ranked, "term_scale_cp", "N16_winner")
        self.assertAlmostEqual(r["flip_value"], 0.538343, places=5)

    def test_pp_n16_anchor(self):
        r = _row(self.ranked, "term_scale_pp", "N16_winner")
        self.assertAlmostEqual(r["flip_value"], 1.857551, places=5)

    @pytest.mark.slow
    def test_bw_anchor(self):
        r = _row(self.ranked, "achieved_bw_scale", "N8_winner")
        self.assertAlmostEqual(r["flip_value"], 0.814132, places=5)

    def test_pp_n16_seq32768_anchor(self):
        r = _row(self.ranked, "term_scale_pp", "N16_seq32768")
        self.assertAlmostEqual(r["flip_value"], 1.041858, places=5)

    def test_cp_n16_seq32768_anchor(self):
        r = _row(self.ranked, "term_scale_cp", "N16_seq32768")
        self.assertAlmostEqual(r["flip_value"], 0.97326, places=5)

    def test_cp_n32_seq32768_anchor(self):
        r = _row(self.ranked, "term_scale_cp", "N32_seq32768")
        self.assertAlmostEqual(r["flip_value"], 1.302365, places=5)

    def test_microbatch_n16_seq32768_anchor(self):
        r = _row(self.ranked, "microbatch_factor", "N16_seq32768")
        self.assertAlmostEqual(r["flip_value"], 2.090181, places=5)

    def test_nulls_sorted_last(self):
        # all rows with no flip must come after every ranked flip row
        seen_null = False
        for r in self.ranked:
            if r["flip_value"] is None:
                seen_null = True
            else:
                self.assertFalse(seen_null, "a flip row appeared after a null row")

    def test_measured_sides_contract(self):
        for r in self.ranked:
            ms = r["measured_sides"]
            self.assertIsInstance(ms, list)
            self.assertEqual(ms, sorted(ms))
            for s in ms:
                self.assertIn(s, ("up", "down"))




    def _top_for_verdict(self, verdict):
        rows = [r for r in self.ranked if r["affected_verdict"] == verdict]
        flips = [r for r in rows if r["fraction_one_sided"] is not None]
        if flips:
            return min(flips, key=lambda r: r["fraction_one_sided"])["parameter"]
        # all-null cell: smallest current_margin wins
        return min(rows, key=lambda r: (r["current_margin"] if r["current_margin"] is not None else 1e9))["parameter"]

    def test_top_row_n64_winner(self):
        self.assertEqual(self._top_for_verdict("N64_winner"), "term_scale_cp")

    def test_top_row_n128_winner(self):
        self.assertEqual(self._top_for_verdict("N128_winner"), "term_scale_cp")

    def test_top_row_n64_seq32768(self):
        self.assertEqual(self._top_for_verdict("N64_seq32768"), "term_scale_cp")

    def test_top_row_n128_seq32768(self):
        # no flip within range; term_scale_pp has the smallest current margin
        self.assertEqual(self._top_for_verdict("N128_seq32768"), "term_scale_pp")

    def test_cp_n64_anchor(self):
        r = _row(self.ranked, "term_scale_cp", "N64_winner")
        self.assertAlmostEqual(r["flip_up"], 1.763004, places=5)

    def test_pp_n64_anchor(self):
        r = _row(self.ranked, "term_scale_pp", "N64_winner")
        self.assertAlmostEqual(r["flip_value"], 2.3599, places=4)

    def test_cp_n128_anchor(self):
        r = _row(self.ranked, "term_scale_cp", "N128_winner")
        self.assertAlmostEqual(r["flip_up"], 1.911146, places=5)

    def test_pp_n128_anchor(self):
        r = _row(self.ranked, "term_scale_pp", "N128_winner")
        self.assertAlmostEqual(r["flip_down"], 0.523246, places=5)

    def test_cp_n64_seq32768_anchor(self):
        r = _row(self.ranked, "term_scale_cp", "N64_seq32768")
        self.assertAlmostEqual(r["flip_up"], 1.233294, places=5)

    def test_pp_n64_seq32768_anchor(self):
        r = _row(self.ranked, "term_scale_pp", "N64_seq32768")
        self.assertAlmostEqual(r["flip_down"], 0.810836, places=5)


if __name__ == "__main__":
    unittest.main()
