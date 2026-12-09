"""gpu-sim-qfgy: the launch floor's spread is a SESSION property, and one slow launch must not set it.

At n=20 the per-cell "p95" index (int(20*0.95)=19) is the MAXIMUM, so one cold/jittered empty launch set
the threshold for every cell in the arm, admission became a lottery (16 of 20 measured runs rejected the
arm's own median cell), and the v2 arm silently shrank from 43/56 to 11/56. The fix estimates the spread
once per session from WARM launches with a statistic one sample cannot move (1.4826*MAD).

Arms 1 and 2 are a matched pair: arm 1 shows the OLD estimator moving by a large factor on a single
outlier (the defect is real), arm 2 shows the NEW one moving by less than 10% on the same change (the
acceptance criterion the reviewer specified).
"""
import importlib.util
import random
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MEASURE = REPO / "experiments" / "gpu-sim-8zqr" / "measure.py"


def _measure():
    spec = importlib.util.spec_from_file_location("qfgy_measure", MEASURE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _measure()

# A realistic warm empty-launch series: ~9.3 us with a few tenths of jitter (the measured floor).
BASE_MS = 0.0093
OUTLIER_MS = 0.0197          # the slow launch the reviewer measured (empty p95 in the v2 rows)


def _jittered(n=20, seed=7, center_ms=BASE_MS, jitter_ms=0.0002):
    rng = random.Random(seed)
    return [center_ms + rng.uniform(-jitter_ms, jitter_ms) for _ in range(n)]


def _spec(**kw):
    d = {"family": "divergent_branch", "build_idx": 0, "op_type": "saxpy",
         "problem_size": 262144, "block": (256, 1, 1), "grid": (1, 1, 1),
         "metadata": {}, "phys": {}}
    d.update(kw)
    return d


def _old_per_cell_within_us(trials):
    """The PRE-FIX estimator, reproduced here so the negative control is about the defect, not the fallback.

    (p95 - p05)/3.29 over the RAW series, with p95's index int(n*0.95): at n=20 that index is 19, i.e. the
    maximum. This is line-for-line what the code did before gpu-sim-qfgy.
    """
    es = sorted(trials)
    p05 = es[max(0, int(len(es) * 0.05))]
    p95 = es[min(len(es) - 1, int(len(es) * 0.95))]
    return (p95 - p05) / 3.29 * 1000.0


def _scale_trials(n=20, seed=11):
    """A scale series well above the floor, so kernel_us is positive and the gate is decided by `threshold`."""
    return _jittered(n=n, seed=seed, center_ms=0.0200, jitter_ms=0.0002)


class QfgySessionFloorTest(unittest.TestCase):
    def test_the_old_per_cell_estimator_moves_by_a_large_factor_on_one_outlier(self):
        """Negative control: the defect itself, reproduced with the pre-fix formula.

        One slow launch out of twenty must multiply the pre-fix sigma by a large factor -- if this stops
        being true, the arm below is no longer testing a real defect.
        """
        quiet = _jittered()
        one_slow = list(quiet)
        one_slow[-1] = OUTLIER_MS          # a slow launch anywhere in the series, not only the first
        base = _old_per_cell_within_us(quiet)
        moved = _old_per_cell_within_us(one_slow)
        self.assertGreater(moved / base, 5.0,
                           "the pre-fix estimator is expected to move >5x on one outlier (it is the bug)")

    def test_the_session_estimator_moves_by_less_than_ten_percent(self):
        """The acceptance criterion: the same single-outlier change must not move the session floor."""
        quiet = _jittered()
        one_slow = list(quiet)
        one_slow[0] = OUTLIER_MS
        a = M.robust_sigma_us(quiet)
        b = M.robust_sigma_us(one_slow)
        self.assertLess(abs(b - a) / a, 0.10, f"session sigma moved {a:.3f} -> {b:.3f} us")

    def test_a_cold_first_launch_is_discarded_before_estimating(self):
        """Trial 0 was the max in 75% of measured runs: warming up must remove it from the estimate.

        Run on a SESSION-sized pool (60 launches): the discard shifts which 55 samples remain, so allow the
        pool-shift noise -- what must not happen is the cold launch dominating the estimate the way it did
        under the pre-fix formula.
        """
        warm_series = _jittered(n=M.SESSION_TRIALS)
        cold_start = [OUTLIER_MS] + warm_series
        a = M.robust_sigma_us(warm_series)
        b = M.robust_sigma_us(cold_start)
        self.assertLess(abs(b - a) / a, 0.10, f"cold launch moved the sigma {a:.3f} -> {b:.3f} us")
        old_quiet = _old_per_cell_within_us(warm_series[:20])
        old_cold = _old_per_cell_within_us(([OUTLIER_MS] + warm_series)[:20])
        self.assertGreater(old_cold / old_quiet, 5.0,
                           "the pre-fix formula is expected to be dominated by the cold launch")

    def test_every_cell_in_a_session_shares_one_threshold(self):
        """The design point: the spread is a session property, so two cells cannot disagree about it."""
        session = M.robust_sigma_us(_jittered())
        small = _spec(problem_size=262144)
        large = _spec(problem_size=16777216, build_idx=1)
        r_small = M.build_row(small, _scale_trials(), _jittered(seed=3), session_within_us=session)
        r_large = M.build_row(large, _scale_trials(seed=4), _jittered(seed=5), session_within_us=session)
        self.assertEqual(r_small["within_std_us"], r_large["within_std_us"])
        self.assertEqual(r_small["estimator"], "session_mad_floor")
        # without the session value the two cells estimate differently from different 20-sample draws
        p_small = M.build_row(small, _scale_trials(), _jittered(seed=3, jitter_ms=0.0004))
        p_large = M.build_row(large, _scale_trials(seed=4), _jittered(seed=5, jitter_ms=0.0004))
        self.assertNotEqual(p_small["within_std_us"], p_large["within_std_us"])

    def test_the_residual_floor_is_the_measured_launch_floor_and_still_binds(self):
        """The residual is gpu-sim-6ofy's MEASURED launch floor (1.184 us), not a size table.

        This arm replaces one that pinned nearest_residual(262144) == 78.0 and threshold == 390.0:
        those described the five-point table that gpu-sim-6ofy DELETED, and a pin on them would land
        an assertion the next bead must break (the rework's item 1). What survives is the UNIT band:
        residual_us is MICROSECONDS, and a millisecond quantity used as microseconds is < 1.
        """
        residual_us = M.nearest_residual(262144)
        self.assertEqual(residual_us, M.RESIDUAL_US,
                         "nearest_residual must return the contract's measured floor")
        self.assertAlmostEqual(residual_us, 1.184, places=3,
                               msg="the measured launch floor is 1.184 us (gpu-sim-6ofy)")
        # the size is accepted and IGNORED: no table may return
        self.assertEqual(M.nearest_residual(1024), M.nearest_residual(16777216),
                         "a size-dependent residual means a table came back")
        row = M.build_row(_spec(problem_size=262144), _scale_trials(), _jittered(),
                          session_within_us=0.01)
        self.assertAlmostEqual(row["threshold_us"], 5 * residual_us, places=6,
                               msg="5 * 1.184 = 5.92 us on a session whose own sigma is below the floor")
        self.assertAlmostEqual(row["threshold_us"], 5.92, places=6)
        self.assertEqual(row["residual_us"], residual_us)
        self.assertGreaterEqual(row["residual_us"], 1.0,
                                "residual_us is MICROSECONDS; an ms value passed as us is < 1")


if __name__ == "__main__":
    unittest.main()


class FixedCorpusAdmission(unittest.TestCase):
    """Admission, re-derived from the committed measured inputs through the LIVE contract.

    threshold_us = LAUNCH_FACTOR * max(within_us, nearest_residual(size))   (both MICROSECONDS)
    admitted     <=> kernel_us >= threshold_us

    It reads nearest_residual, NOT the corpus's stored residual_us/threshold_us: those columns are
    PRE-FIX (the deleted table's ms value used as us), and the unit fix is exactly why the record must
    not trust them. Every count below is what the rows say at the contract now in measure.py
    (RESIDUAL_US = 1.184, which does not bind: every session sigma here is larger).
    """

    TOLERANCE_CELLS = 0   # counts are exact integers; a contract change moves one and must fail here

    def _rows(self, name):
        import json
        path = REPO / "experiments" / "gpu-sim-u5r4" / name
        with path.open() as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def _pair(self, side):
        import json
        path = REPO / "experiments" / "gpu-sim-qfgy" / ("pair_20261206_%s.jsonl" % side)
        with path.open() as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def _admit(self, rows, residual_us=None, budget_us=None):
        """Admitted count (and, with budget_us, the admitted kernels and how many fit the budget)."""
        kernels = []
        for r in rows:
            residual = (M.nearest_residual(float(r["size"])) if residual_us is None else float(residual_us))
            self.assertGreaterEqual(residual, 1.0,
                                    "nearest_residual must return MICROSECONDS")
            within = float(r.get("within_std_us", r.get("within_us", 0.0)) or 0.0)
            derived = M.LAUNCH_FACTOR * max(within, residual)
            if float(r["kernel_us"]) > 0 and not r.get("grid_capped") and float(r["kernel_us"]) >= derived:
                kernels.append(float(r["kernel_us"]))
        if budget_us is None:
            return len(kernels)
        return len(kernels), len([k for k in kernels if k <= budget_us]), sorted(round(k, 3) for k in kernels)

    def test_the_pre_fix_corpus_admits_1_of_56_at_the_measured_floor(self):
        rows = [r for r in self._rows("measured_rows_v2.jsonl") if r["family"] == "divergent_branch"]
        self.assertEqual(len(rows), 56)
        self.assertEqual(self._admit(rows), 1)

    def test_the_contract_constants_are_the_ones_the_arms_use(self):
        """ASK-4 item 1/2: one source, and the arms READ it."""
        self.assertEqual(M.LAUNCH_FACTOR, 5.0)
        self.assertEqual(M.SESSION_WARM, M.WARM_LAUNCHES)
        self.assertEqual(M.ROBUST_FACTOR, 1.4826)

    def test_robust_sigma_is_pinned_to_an_ABSOLUTE_value(self):
        """ASK-4 item 4: a fixed series must produce a FIXED absolute sigma."""
        warm_ms = [0.0100, 0.0102, 0.0098, 0.0101, 0.0099,
                   0.0100, 0.0101, 0.0099, 0.0100, 0.0100]
        sigma_us = M.robust_sigma_us([0.0500] * M.SESSION_WARM + warm_ms)
        self.assertAlmostEqual(sigma_us, 0.14826, places=6,
                               msg="robust_sigma_us is not the named constant times the MAD of the WARM trials")
        self.assertAlmostEqual(
            M.robust_sigma_us([9.9] * M.SESSION_WARM + warm_ms), sigma_us, places=12,
            msg="the warm-discard count is not being applied")

    def test_the_post_fix_corpus_admits_1_of_56_through_the_contract(self):
        rows = [r for r in self._rows("measured_rows_v2_sessionfloor.jsonl") if r["family"] == "divergent_branch"]
        self.assertEqual(len(rows), 56)
        self.assertEqual(self._admit(rows), 1)

    def test_the_pair_limbs_admit_11_and_13_at_the_measured_floor(self):
        """THE ADMISSION RESULT (the rework's item A): 11/56 on the AFTER limb, 13/56 on the BEFORE.

        13 is the BEFORE limb at the SAME live contract -- not 15, which is the instrument comparison
        on the superseded table and lives in the record's row (i), never here.
        """
        after = self._pair("after")
        before = self._pair("before")
        self.assertEqual(len(after), 56)
        self.assertEqual(len(before), 56)
        self.assertEqual(self._admit(after), 11)
        self.assertEqual(self._admit(before), 13)

    def test_the_deleted_tables_78_us_admits_0_of_56_on_both_limbs(self):
        """ITEM C, kept as EVIDENCE: the deleted table's 0.078 ms read honestly as 78 us.

        This is the number that refuted the table (5 * 78 = 390 us against 45-48 us kernels) and it is
        NOT the headline and NOT current admission. It is computed through an EXPLICIT residual
        override, because the live contract no longer contains 78 us anywhere.
        """
        self.assertEqual(self._admit(self._pair("after"), residual_us=78.0), 0)
        self.assertEqual(self._admit(self._pair("before"), residual_us=78.0), 0)

    def test_the_headline_disjunction_admission_and_budget(self):
        """ITEM D, the headline: the admitted cells are clean of the noise floor and OUTSIDE the budget.

        11 of 56 admit; NONE of those 11 is within 40 us. A cell here can clear the noise floor or stay
        inside the budget, not both -- that is what ptr5's m=32/64 arms have to change.
        """
        admitted, within_budget, kernels = self._admit(self._pair("after"), budget_us=40.0)
        self.assertEqual(admitted, 11)
        self.assertEqual(within_budget, 0,
                         "the disjunction moved: an admitted cell now fits the 40 us budget")
        self.assertEqual((kernels[0], kernels[-1]), (45.024, 48.064),
                         "the admitted cells' measured kernel range moved")
