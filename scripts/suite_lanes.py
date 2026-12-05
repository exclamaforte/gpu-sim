#!/usr/bin/env python3
"""gpu-sim-fwc6: the suite's two lanes, defined in ONE place.

The suite is ~26 minutes on a 2-core box shared with another project; it was
22.5 minutes seven weeks ago. Every bead paid the full cost, every time, because
there was no budget and no lane. This module is the recorded rule:

  FAST lane (the gate's default): every test EXCEPT those carrying
      @pytest.mark.slow. A test is marked slow when its MEASURED wall time is at
      or above SLOW_LANE_THRESHOLD_S (measurement, threshold and the exact list:
      experiments/gpu-sim-fwc6/).
  SLOW lane (full / nightly): the whole suite, selected with
      GPUSIM_FULL_SUITE=1 (or `-m slow` to run only the slow tests).

Why a measured threshold and not a fixed budget in seconds: this box is shared
with another project (PI note on this bead, 2026-11-03) -- a foreign job can
make an honest 70 s test take 301 s. The threshold is therefore applied to a
committed measurement taken on a named host under named conditions, never to a
live run, and a live run only REPORTS what it saw (see report_over_threshold).
tests/test_fwc6_slow_lane.py refuses a marked set that disagrees with the
committed measurement, and refuses these constants disagreeing with
experiments/gpu-sim-fwc6/policy.json.
"""
import os

SLOW_LANE_THRESHOLD_S = 90.0
FAST_LANE_BUDGET_S = 1100.0
FULL_SUITE_ENV = "GPUSIM_FULL_SUITE"
MARKER = "slow"


def full_suite_requested(env=None):
    """True when the caller asked for the full (slow) lane."""
    return (env if env is not None else os.environ).get(FULL_SUITE_ENV) == "1"


def is_slow(item):
    return item.get_closest_marker(MARKER) is not None


def deselect_slow(config, items):
    """Fast lane: drop slow-marked items in place. Returns the count."""
    if full_suite_requested():
        return 0
    keep, dropped = [], 0
    for item in items:
        if is_slow(item):
            dropped += 1
        else:
            keep.append(item)
    items[:] = keep
    return dropped


def report_over_threshold(walls, threshold=None):
    """(wall, nodeid) for every test THIS run measured at/over the threshold.

    Reporting only: a timing report must never be the sole evidence for a
    failure, and on a shared box wall time alone cannot distinguish "this test
    got slower" from "the neighbour took the cores" (gpu-sim-kme7).
    """
    threshold = SLOW_LANE_THRESHOLD_S if threshold is None else threshold
    return sorted(((wall, nodeid) for nodeid, wall in walls.items()
                   if wall >= threshold), reverse=True)
