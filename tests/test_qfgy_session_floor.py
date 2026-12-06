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

    def test_the_residual_floor_is_microseconds_and_still_binds(self):
        """The residual table is MILLISECONDS; the contract compares MICROSECONDS (PI 13:39, unit fix).

        This arm replaces one that asserted threshold_us == 5 * nearest_residual(262144) == 0.39 and so
        PINNED the mixed us-vs-ms max as the contract (reviewer, NEEDS-REWORK on 9feb1eb4). The unit is
        named on both sides now: 0.078 ms is 78 us, so a tight session's floor is 390 us. The row band at
        the end is the assertion that would have caught the original bug: an ms value passed as us is < 1.
        """
        residual_us = M.nearest_residual(262144)
        self.assertEqual(residual_us, 78.0, "nearest_residual must return MICROSECONDS: 0.078 ms is 78 us")
        row = M.build_row(_spec(problem_size=262144), _scale_trials(), _jittered(),
                          session_within_us=0.01)
        self.assertAlmostEqual(row["threshold_us"], 5 * residual_us, places=6)
        self.assertAlmostEqual(row["threshold_us"], 390.0, places=6,
                               msg="a tight session must bind on the unit-correct 5 * 78 us residual floor")
        self.assertEqual(row["residual_us"], residual_us)
        self.assertGreaterEqual(row["residual_us"], 1.0,
                                "residual_us is MICROSECONDS; an ms value passed as us is < 1")


if __name__ == "__main__":
    unittest.main()


class FixedCorpusAdmissionTest(unittest.TestCase):
    """ASK 4 (reviewer's REQUIRED item on gpu-sim-qfgy): pin admission on the FIXED reference corpora.

    Before this arm, cells_admit_new was read from the rows' STORED target_usable field
    (experiments/gpu-sim-qfgy/gen_metrics.py), so a contract change to the session estimator's factor
    (1.4826), SESSION_TRIALS or SESSION_WARM would move the threshold and the admission WITHOUT failing any
    arm -- the record would simply restate whatever the rows said.

    This re-derives admission from the committed measured inputs through the LIVE contract:
        threshold_us = LAUNCH_FACTOR * max(within_std_us, nearest_residual(size))   (both MICROSECONDS)
        admitted     <=> kernel_us >= threshold_us                                  (clear the noise floor)
    and it reads nearest_residual, NOT the corpus's stored residual_us/threshold_us: those columns are
    PRE-FIX (the ms value used as us), and the unit fix is exactly why the record must not trust them.
    Both corpora admit 0 of 56 under the unit-correct contract: the residual floor (20-390 us) is above
    every kernel here. The gemm_naive rows are excluded on purpose -- their thresholds are exactly
    5*residual, a compute-bound floor, not this estimator (that is the other half of the same review).
    """

    TOLERANCE_US = 1e-6
    TOLERANCE_CELLS = 0   # counts are exact integers; a contract change moves one and must fail here

    def _rows(self, name):
        import json
        path = REPO / "experiments" / "gpu-sim-u5r4" / name
        with path.open() as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def _floor(self):
        """The 5x threshold implied by the ONE measured session floor (a TEST-side bound, not a record claim).

        The record no longer states a "shared threshold": under the unit-correct contract every cell's
        threshold is the residual floor (20-390 us here), and 5*sigma describes no cell (the old 5.219 us
        was the pre-fix mixed-unit figure; PI steer on the qfgy rework). This derives the bound from the
        measured session sigma; the generator hands the same sigma through the environment because the
        staleness stage MOVES metrics.json aside before it runs the measuring command -- an arm that opened
        the record would fail on a file the command is about to produce (measured: FileNotFoundError).
        """
        import json
        import os
        pinned = os.environ.get("GPUSIM_QFGY_SESSION_FLOOR_US")
        if pinned:
            return float(pinned)
        return M.LAUNCH_FACTOR * float(
            json.loads((REPO / "experiments" / "gpu-sim-qfgy" / "metrics.json").read_text())[
                "session_floor_us"])

    def _admit(self, rows, floor_us=0.0):
        """Effective threshold = max(per-cell UNIT-CORRECT launch floor, the shared session floor)."""
        admitted = 0
        for r in rows:
            # gpu-sim-qfgy ASK-4 item 3: the multiplier comes from the LIVE
            # contract (measure.LAUNCH_FACTOR), never a literal here. A literal
            # was measured invisible: changing the live factor 5 -> 4 at all
            # four sites in measure.py left every arm passing, because the arms
            # compared ratios against stored rows instead of consulting it.
            # ASK-4 + the unit fix: the residual comes from the contract too (us),
            # never from the corpus's stored ms value under a _us name.
            residual_us = M.nearest_residual(float(r["size"]))
            self.assertGreaterEqual(residual_us, 1.0,
                                    "nearest_residual must return MICROSECONDS (the table is ms)")
            derived = max(M.LAUNCH_FACTOR * max(float(r["within_std_us"]), residual_us), floor_us)
            admitted += 1 if float(r["kernel_us"]) >= derived else 0
        return admitted

    def test_the_pre_fix_corpus_admits_0_of_56_under_the_unit_correct_contract(self):
        rows = [r for r in self._rows("measured_rows_v2.jsonl") if r["family"] == "divergent_branch"]
        self.assertEqual(len(rows), 56)
        self.assertEqual(self._admit(rows), 0)


    def test_the_contract_constants_are_the_ones_the_arms_use(self):
        """ASK-4 item 1/2: one source, and the arms READ it.

        The contract's constants are named and the arms import them, so a change
        to the multiplier or the warm-discard count is a change the arms see.
        """
        self.assertEqual(M.LAUNCH_FACTOR, 5.0)
        self.assertEqual(M.SESSION_WARM, M.WARM_LAUNCHES)
        self.assertEqual(M.ROBUST_FACTOR, 1.4826)

    def test_robust_sigma_is_pinned_to_an_ABSOLUTE_value(self):
        """ASK-4 item 4: a fixed series must produce a FIXED absolute sigma.

        Ratio-only arms cancel a constant factor: the reviewer measured that
        1.4826 -> 2.0 changed nothing. This arm pins the ABSOLUTE number, so the
        factor is observable, and it also pins the warm-discard count by
        checking that the discarded prefix does not influence the result.
        """
        # NOTE the length: warm() keeps a series WHOLE when trimming would gut it
        # (len <= 2*WARM_LAUNCHES), so this fixture must be longer than that or it
        # measures the untrimmed series -- measured: 10 samples gave 29.5us here.
        warm_ms = [0.0100, 0.0102, 0.0098, 0.0101, 0.0099,
                   0.0100, 0.0101, 0.0099, 0.0100, 0.0100]
        sigma_us = M.robust_sigma_us([0.0500] * M.SESSION_WARM + warm_ms)
        # MAD of the five warm values is 0.0001 ms -> 0.1 us; sigma = 1.4826*0.1
        self.assertAlmostEqual(sigma_us, 0.14826, places=6,
                               msg="robust_sigma_us is not the named constant times "
                                   "the MAD of the WARM trials")
        # the cold prefix is discarded: the same warm series with a wildly
        # different cold prefix yields the identical sigma
        self.assertAlmostEqual(
            M.robust_sigma_us([9.9] * M.SESSION_WARM + warm_ms), sigma_us, places=12,
            msg="the warm-discard count is not being applied")

    def test_the_post_fix_corpus_admits_0_of_56_through_the_contract(self):
        rows = [r for r in self._rows("measured_rows_v2_sessionfloor.jsonl") if r["family"] == "divergent_branch"]
        self.assertEqual(len(rows), 56)
        self.assertEqual(self._admit(rows, floor_us=self._floor()), 0)
