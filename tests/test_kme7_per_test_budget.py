"""gpu-sim-kme7: the per-test wall budget, and the honest-timeout path under it.

The e2lf test (tests/test_e2lf_gate_append_only.py::test_stage_fails_on_induced_violation_and_leaves_
no_worktree) runs the FULL append-only walk: ~113 ledger rows, one of them a REAL 2-rank collective
through gpqueue. That walk outgrew the 300 s per-test budget, so the test failed on a cold tree at main
itself (300.57 s) and would have failed for EVERY submission -- the worst failure mode we have, because it
looks like every branch is broken.

The fix is the gpu-sim-qpzu shape: a measured budget that is raised for the test that needs it, with the
measurement NAMED, a floor that refuses a lower budget, and the honest-timeout path kept measurable so a
raise cannot quietly convert a genuine hang into a pass. It is NOT a cheaper walk: no row is skipped,
sampled or deselected, and the test is not deleted or marked skip.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E2LF_TEST = ROOT / "tests" / "test_e2lf_gate_append_only.py"
E2LF_NAME = "test_stage_fails_on_induced_violation_and_leaves_no_worktree"

# Cold-tree measurements of the walk itself (disposable worktree, no GPU, 2026-12-01), the number the
# override in conftest.py has to beat:
#   main 6f5c414a: the stage alone takes 358 s; the TEST failed at 300.57 s on the old budget.
#   ueel tip 1ed0f336: the stage alone takes 347 s.
# The hqxw row additionally spends ~60 s on a systematically failing first attempt plus a retry under load
# (5 of 5 observed batches), so a budget sized to the cold number alone would still be a coin flip.
MEASURED_WALK_S = 358
# The test's OWN subprocess timeout. A budget below it would let this alarm fire first and report
# "budget exceeded" for a walk that was going to name itself; a budget above it keeps the diagnosis.
E2LF_INNER_TIMEOUT_S = 900


def _conftest():
    return (ROOT / "conftest.py").read_text()


def _override_for(name):
    m = re.search(r"PER_TEST_BUDGET_OVERRIDES = \{(.*?)\n\}", _conftest(), re.S)
    assert m, "conftest.py has no PER_TEST_BUDGET_OVERRIDES table"
    hit = re.search(r'"%s":\s*(\d+)' % re.escape(name), m.group(1))
    assert hit, "no budget override for %s" % name
    return int(hit.group(1))


def _default_budget():
    m = re.search(r"^PER_TEST_BUDGET_S = (\d+)$", _conftest(), re.M)
    assert m, "conftest.py has no single PER_TEST_BUDGET_S assignment"
    return int(m.group(1))


def test_the_walk_test_has_room_for_its_own_workload():
    """The budget must beat the measurement with REAL headroom, not by a few seconds."""
    budget = _override_for(E2LF_NAME)
    assert budget >= 2 * MEASURED_WALK_S, (
        "the e2lf walk budget is %ss; the walk measured %ss cold at main 6f5c414a (358 s) and 347 s at "
        "ueel's tip, plus ~60 s of queue latency on the hqxw row in 5 of 5 observed batches -- a budget "
        "under twice the measurement is the 0.57 s margin that made main red by construction"
        % (budget, MEASURED_WALK_S))


def test_the_budget_is_above_the_walks_own_timeout():
    """The inner timeout names the walk; this alarm only says 'budget exceeded'."""
    budget = _override_for(E2LF_NAME)
    inner = re.search(r"timeout=(\d+)\)", E2LF_TEST.read_text())
    assert inner, "the e2lf test no longer passes an explicit subprocess timeout"
    assert int(inner.group(1)) == E2LF_INNER_TIMEOUT_S, (
        "the e2lf test's subprocess timeout is now %s; this test and the conftest override were written "
        "against %ss" % (inner.group(1), E2LF_INNER_TIMEOUT_S))
    assert budget > int(inner.group(1)), (
        "the per-test budget (%ss) must stay ABOVE the walk's own %ss timeout, or a genuinely stuck walk "
        "is reported as an infrastructure budget hit instead of by the stage that knows what it was doing"
        % (budget, inner.group(1)))


def test_every_other_test_keeps_the_default():
    """No blanket raise: the default still catches a hang in the other ~1500 tests."""
    assert _default_budget() == 300, (
        "the DEFAULT per-test budget changed to %ss; only the walk needs more, and a blanket raise "
        "weakens the hang guard for every other test" % _default_budget())


def test_every_override_names_a_test_that_exists():
    """An override for a renamed/removed test is a silent exemption that never applies again."""
    table = re.search(r"PER_TEST_BUDGET_OVERRIDES = \{(.*?)\n\}", _conftest(), re.S).group(1)
    names = re.findall(r'"([A-Za-z0-9_]+)":\s*\d+', table)
    assert names, "the override table names no tests"
    defined = set()
    for path in (ROOT / "tests").glob("test_*.py"):
        defined |= set(re.findall(r"^def ([A-Za-z0-9_]+)\(", path.read_text(), re.M))
    missing = sorted(n for n in names if n not in defined)
    assert not missing, "budget overrides name tests that do not exist: %s" % missing


def _plant_dir(name):
    """A path INSIDE the repo: pytest only applies conftest.py from the rootdir downwards, so a plant under
    /tmp would never meet the autouse budget fixture -- measured: it slept 120 s and PASSED."""
    d = ROOT / ".lab" / "tmp" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _run_pytest(path, budget):
    env = dict(os.environ, LAB_PER_TEST_BUDGET_S=str(budget))
    return subprocess.run([sys.executable, "-m", "pytest", str(path), "-q", "-p", "no:cacheprovider"],
                          cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300)


def test_plant_a_genuine_hang_still_fails_and_names_itself():
    """PLANT: the raise must not convert a hang into a pass.

    A test that truly hangs gets the SAME honest-timeout path at the new budget: the run fails, the marker
    says it is infrastructure and not a product defect, and the budget it names is the one in force.
    """
    hang = _plant_dir("kme7-plant-hang") / "test_kme7_hang.py"
    hang.write_text("import time\n\n\ndef test_this_hangs():\n    time.sleep(120)\n")
    try:
        r = _run_pytest(hang, budget=2)
    finally:
        hang.unlink(missing_ok=True)
    out = r.stdout + r.stderr
    assert r.returncode != 0, "a hanging test PASSED under a 2 s budget:\n" + out
    assert "TEST TIMEOUT (infrastructure, not a product defect)" in out, out
    assert "per-test wall budget 2s exceeded" in out, out
    assert "TimeoutError" in out, out


def test_control_the_same_budget_still_lets_a_fast_test_pass():
    """Without this, the plant above would also pass if the budget machinery simply broke everything."""
    fast = _plant_dir("kme7-plant-fast") / "test_kme7_fast.py"
    fast.write_text("def test_this_is_quick():\n    assert 1 + 1 == 2\n")
    try:
        r = _run_pytest(fast, budget=2)
    finally:
        fast.unlink(missing_ok=True)
    out = r.stdout + r.stderr
    assert r.returncode == 0, "a fast test failed under a 2 s budget:\n" + out
    assert "1 passed" in out, out
