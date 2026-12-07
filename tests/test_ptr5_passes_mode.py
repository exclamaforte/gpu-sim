"""gpu-sim-ptr5: the --passes K mode, tested WITHOUT a device.

The mode exists so a cell can be made to do enough work that its timed region is separable from a
launch. Two properties are the whole design and both are asserted here without a GPU:

  1. K launches sit INSIDE ONE timed event pair (so the measurement is one warm region, not K
     separately-timed launches that would re-measure launch overhead K times), and
  2. the FLOOR and the BUDGET are both compared with the timed TOTAL. K makes work separable from a
     launch; it does NOT divide the floor.

The device arms (K=16 ~20.8 us, K=30 ~38.9 us) are run later, in one quiet session, against that
session's own floor. What is testable here is the generator, the row shaping, and the arithmetic the
arms are judged on.
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "gpu-sim-8zqr"))

import measure  # noqa: E402
from epic_u2o import generator_stage3  # noqa: E402
from epic_u2o.kernel_driver import synthesize  # noqa: E402

# the per-pass cost measured by gpu-sim-21no at 16 MiB, and the budget ptr5 is judged against
US_PER_PASS_21NO = 1.298
BUDGET_US = 40.0

# a REAL generator spec, so the launcher under test is the one build.py compiles
SPEC = next(iter(generator_stage3.generate_kernels(max_kernels=5))).to_dict()


def _row(passes, total_us, size=1048576):
    """A row as build_row would shape it, from a timed total of total_us."""
    d = dict(SPEC, family="x", build_idx=0, problem_size=size, passes=passes)
    # build_row subtracts the empty floor, so pass the total as the scale median with no empty time
    return measure.build_row(d, [total_us / 1000.0] * 20, [0.0] * 20)


# ---------------------------------------------------------------- the generated launcher
def test_k_launches_sit_inside_one_event_pair():
    src = synthesize(SPEC, k=30)
    start = src.index("cudaEventRecord(start)")
    stop = src.index("cudaEventRecord(stop)")
    loop = src.index("for (int kk = 0; kk < 30; kk++)")
    assert start < loop < stop, "the K-loop is not between the two event records"
    # one pair per trial, not one pair per pass: the loop mentions the call, the events do not
    assert src.count("cudaEventRecord(start)") == 1, src.count("cudaEventRecord(start)")
    assert src.count("cudaEventRecord(stop)") == 1


def test_the_total_is_reported_beside_the_per_pass_time():
    """time_ms keeps its meaning (8yb4 divides by K in the driver and documents it); the TOTAL is
    added beside it, because the total is what the event pair actually timed."""
    src = synthesize(SPEC, k=30)
    printf = [ln for ln in src.splitlines() if "time_ms_total" in ln]
    assert len(printf) == 1, printf
    line = printf[0]
    # the same printf carries the per-pass time, K, and the timed total
    assert "time_ms" in line and "time_ms_total" in line
    assert "ms / 30" in line, line          # per-pass stays what it was
    assert ", ms);" in line, line           # and the total is the untruncated elapsed value


def test_k1_source_is_unchanged():
    src = synthesize(SPEC, k=1)
    assert "for (int kk" not in src
    assert "time_ms_total" not in src


# ---------------------------------------------------------------- row shaping
def test_row_shaping_keeps_kernel_us_and_adds_the_total_and_the_per_pass():
    r = _row(passes=16, total_us=20.768)
    assert r["passes"] == 16
    assert r["kernel_us_total"] == pytest.approx(r["kernel_us"])   # K=1 rows keep their meaning
    assert r["kernel_us_per_pass"] == pytest.approx(20.768 / 16)
    r1 = _row(passes=1, total_us=6.5)
    assert r1["kernel_us_per_pass"] == pytest.approx(6.5)
    assert r1["passes"] == 1


def test_a_non_positive_or_missing_passes_value_is_refused():
    """The refusal must NAME the reason: `pytest.raises(SystemExit)` alone passes on any exit at all,
    including an unrelated crash, and this arm exists to pin a launch-count refusal, not an exit."""
    d = dict(SPEC, family="x", build_idx=0, passes=0)
    with pytest.raises(SystemExit) as exc:
        measure.build_row(d, [0.001] * 20, [0.0] * 20)
    assert "passes" in str(exc.value)
    assert "not a launch count" in str(exc.value)


# ---------------------------------------------------------------- the two comparisons
def test_the_floor_is_compared_with_the_total_not_with_the_per_pass():
    """1 MiB's floor is 5 * 1.184 = 5.92 us. A 16-pass cell timed at 20 us is ADMITTED (its total
    clears the floor); a 16-pass cell timed at 5 us is NOT, even though one pass is far below the
    floor -- if the floor were divided by K, the second would be admitted and the first would be
    admitted for the wrong reason."""
    admitted = _row(passes=16, total_us=20.0)
    assert admitted["threshold_us"] == pytest.approx(5.92)
    assert admitted["kernel_us_per_pass"] < admitted["threshold_us"] < admitted["kernel_us_total"]
    assert admitted["target_usable"] is True

    too_light = _row(passes=16, total_us=5.0)
    assert too_light["kernel_us_total"] < too_light["threshold_us"]
    assert too_light["target_usable"] is False
    assert too_light["rejection_reason"] == "below_threshold"


def test_the_budget_is_checked_on_the_same_total():
    """The arm arithmetic, stated as the acceptance it is: at 1.298 us/pass, K=16 costs 20.768 us and
    K=30 costs 38.94 us inside a 40 us budget, while K=32 (41.536) does not fit."""
    for k, total, fits in ((16, 20.768, True), (30, 38.94, True), (32, 41.536, False)):
        r = _row(passes=k, total_us=total)
        assert r["kernel_us_total"] == pytest.approx(total, abs=1e-6)
        assert measure.within_budget(r, BUDGET_US) is fits, (k, total, fits)
        # and the same verdict read off ONE pass would be inverted for the fitting arms:
        assert (r["kernel_us_per_pass"] <= BUDGET_US) is True


def test_the_predictions_the_arms_are_judged_against_reproduce():
    """1.298 us/pass from gpu-sim-21no, times K: the two arm predictions the bead names."""
    assert US_PER_PASS_21NO * 16 == pytest.approx(20.768)
    assert US_PER_PASS_21NO * 30 == pytest.approx(38.94)
    assert US_PER_PASS_21NO * 32 == pytest.approx(41.536)


# ---------------------------------------------------------------- K cannot be relabelled
def test_a_passes_flag_that_disagrees_with_the_manifest_is_refused():
    specs = [{"passes": 16}, {"passes": 16}]
    assert measure.resolve_passes(specs, None) == 16
    assert measure.resolve_passes(specs, 16) == 16
    with pytest.raises(SystemExit):
        measure.resolve_passes(specs, 30)
    with pytest.raises(SystemExit):
        measure.resolve_passes([{"passes": 16}, {"passes": 30}], None)
    # a pre-ptr5 manifest has no passes key and means K=1
    assert measure.resolve_passes([{"family": "x"}], None) == 1


# ---------------------------------------------------------------- the smoke's finding
def test_harness_telemetry_is_not_a_trial():
    """FOUND BY THE SMOKE (gpqueue job 20261207t051348-451a6b61), not by reasoning: the harness
    prepends its own JSON telemetry to a run's stdout, so "a JSON line" is not "a trial". The first
    cut of the K check read `{"mem": ...}`, found no "k" field, defaulted it to 1 and refused a
    perfectly good K=2 binary."""
    stdout = ('{"mem": {"delta_mb": 2.0, "free_after_mb": 30690.2}}\n'
              '{"trial": 0, "time_ms": 0.004032, "k": 2, "time_ms_total": 0.008064}\n'
              '{"trial": 1, "time_ms": 0.003504, "k": 2, "time_ms_total": 0.007008}\n')
    assert measure.parse_trials(stdout, 2) == [0.008064, 0.007008]
    # and the K=1 path is equally unaffected by telemetry
    assert measure.parse_trials('{"mem": {}}\n{"trial": 0, "time_ms": 0.5}\n', 1) == [0.5]


def test_a_k_mismatch_in_a_real_trial_still_refuses():
    """Each refusal must name the K it saw and the manifest's K: "exited" is not the finding."""
    with pytest.raises(SystemExit) as exc:
        measure.parse_trials('{"mem": {}}\n{"trial": 0, "time_ms": 0.004, "k": 1}\n', 2)
    assert "k=1" in str(exc.value), str(exc.value)
    assert "manifest says" in str(exc.value), str(exc.value)
    with pytest.raises(SystemExit) as exc:
        measure.parse_trials('{"trial": 0, "time_ms": 0.004, "k": 3, "time_ms_total": 0.012}\n', 2)
    assert "k=3" in str(exc.value), str(exc.value)
    assert "manifest says" in str(exc.value), str(exc.value)


def test_a_k_row_without_the_total_still_refuses():
    """The refusal must say WHICH field is missing: a K row without time_ms_total cannot be compared
    with the floor, and that is the fact the arm protects."""
    with pytest.raises(SystemExit) as exc:
        measure.parse_trials('{"trial": 0, "time_ms": 0.004, "k": 2}\n', 2)
    assert "no time_ms_total" in str(exc.value), str(exc.value)
