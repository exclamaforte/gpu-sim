"""gpu-sim-fwc6: the fast/slow lane split must agree with the committed measurement.

The lane decision is DATA: experiments/gpu-sim-fwc6/durations.json says what each test
measured, policy.json says the threshold, and a test carries @pytest.mark.slow iff its
measured cost is at or above that threshold. This test refuses drift in either
direction -- an unmarked test that costs more than the threshold (the gate would keep
paying for it) and a marked test that does not (the gate would skip work for no measured
reason). It also refuses the recorded policy disagreeing with the constants the suite
actually uses (scripts/suite_lanes.py), and refuses a fast lane that no longer fits its
own budget.

Why the lane decision is not made from a live run: this box is shared (gpu-sim-kme7), so
a wall time measured here and now cannot tell "slower test" from "busy neighbour". The
committed measurement names the host and conditions it was taken under (conditions.json);
a live run only REPORTS (`[conftest] at/over the ... threshold in THIS run`).
"""
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "experiments" / "gpu-sim-fwc6"
sys.path.insert(0, str(ROOT))

from scripts import suite_lanes  # noqa: E402


def _load(name):
    return json.loads((ART / name).read_text(encoding="utf-8"))


def _per_item():
    return _load("durations.json")["tests"]


def _per_function():
    """base nodeid (no [params]) -> summed measured wall."""
    out = {}
    for nodeid, (wall, _cpu) in _per_item().items():
        base = nodeid.split("[", 1)[0]
        out[base] = round(out.get(base, 0.0) + wall, 3)
    return out


def _marked():
    """(repo-relative path, function name) for every @pytest.mark.slow function."""
    marked = set()
    for path in sorted((ROOT / "tests").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = str(path.relative_to(ROOT))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                try:
                    text = ast.unparse(dec)
                except Exception:  # pragma: no cover - very old syntax
                    continue
                if text in {"pytest.mark.slow", "mark.slow"}:
                    marked.add((rel, node.name))
    return marked


def _is_marked(nodeid, marked):
    path, _, rest = nodeid.partition("::")
    name = rest.rsplit("::", 1)[-1].split("[", 1)[0]
    return (path, name) in marked


def test_policy_numbers_are_the_ones_the_suite_uses():
    policy = _load("policy.json")
    assert policy["slow_lane_threshold_s"] == suite_lanes.SLOW_LANE_THRESHOLD_S
    assert policy["fast_lane_budget_s"] == suite_lanes.FAST_LANE_BUDGET_S
    assert policy["marker"] == suite_lanes.MARKER
    assert suite_lanes.FULL_SUITE_ENV in policy["full_lane_command"]
    # the rule cannot be prose alone: the suite must actually apply it
    conftest = (ROOT / "conftest.py").read_text(encoding="utf-8")
    assert "lanes.deselect_slow" in conftest
    assert "report_over_threshold" in conftest


def test_marked_set_is_exactly_the_measured_over_threshold_set():
    threshold = suite_lanes.SLOW_LANE_THRESHOLD_S
    marked = _marked()
    assert marked, "no test carries @pytest.mark.slow: the slow lane is empty"
    per_function = _per_function()
    over = {base for base, wall in per_function.items() if wall >= threshold}
    marked_ids = {base for base in per_function if _is_marked(base, marked)}
    unmarked_over = sorted(over - marked_ids)
    marked_under = sorted(marked_ids - over)
    assert not unmarked_over, (
        "measured at/over %.0fs but NOT marked slow -- the gate pays for these on every "
        "submission: %s" % (threshold, unmarked_over))
    assert not marked_under, (
        "marked slow but measured UNDER %.0fs -- the gate would skip work for no "
        "measured reason: %s" % (threshold, marked_under))


def test_fast_lane_fits_its_budget():
    marked = _marked()
    per_item = _per_item()
    fast = round(sum(wall for nodeid, (wall, _cpu) in per_item.items()
                     if not _is_marked(nodeid, marked)), 3)
    slow = round(sum(wall for nodeid, (wall, _cpu) in per_item.items()
                     if _is_marked(nodeid, marked)), 3)
    assert fast <= suite_lanes.FAST_LANE_BUDGET_S, (
        "the fast lane's measured cost %.1fs exceeds its budget %.0fs -- raise the "
        "threshold, move more tests to the slow lane, or re-measure (and move the budget "
        "only WITH that measurement)" % (fast, suite_lanes.FAST_LANE_BUDGET_S))
    # the split must actually buy something, not move two tests around
    assert slow >= 0.25 * (fast + slow), (
        "the slow lane is only %.0f%% of the measured per-test wall time (%.0fs of %.0fs): "
        "the threshold is too high to be a budget"
        % (100.0 * slow / (fast + slow), slow, fast + slow))


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
