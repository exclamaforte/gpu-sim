"""gpu-sim-gzct: the residual has ONE source, and no consumer carries a copy that can drift.

The defect this closes is not "a table has wrong numbers" -- it is that four files each held their own
five-entry copy of a measurement that has since been DELETED, so the deleted measurement stayed alive
in four places that nobody would re-derive. Unifying them is only half the fix: a copy that gets
re-introduced later must fail a test, which is what the last arm here does.
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

CONSUMERS = [
    "experiments/gpu-sim-1jf/compute_metrics.py",
    "experiments/gpu-sim-8zqr/parse_powered.py",
    "experiments/gpu-sim-bk9/compute_metrics.py",
    "experiments/gpu-sim-nlgf/measure_power.py",
]

TABLE_RE = re.compile(r"^\s*RESIDUAL(?:_661)?\s*=\s*\{", re.M)


def _load(rel):
    import importlib.util
    path = REPO / rel
    spec = importlib.util.spec_from_file_location("gzct_" + path.stem + str(len(rel)), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_one_source_is_where_the_consumers_point():
    sys.path.insert(0, str(REPO / "experiments" / "gpu-sim-8zqr"))
    sys.path.insert(0, str(REPO))
    import measure
    assert (REPO / "experiments" / "gpu-sim-8zqr" / "measure.py").exists()
    assert measure.RESIDUAL_US == 1.184
    assert "gpu-sim-6ofy" in measure.RESIDUAL_MEASURED_BY
    # the lookup no longer pretends size matters: the measurement retired the table
    assert measure.nearest_residual(1024) == measure.nearest_residual(16777216) == measure.RESIDUAL_US


def test_no_python_file_in_this_tree_defines_a_private_residual_table():
    """A scan, not a judgement: the shape that died. The test file itself names the shape, so it is
    the one file skipped."""
    me = Path(__file__).resolve()
    offenders = []
    for p in REPO.rglob("*.py"):
        if p == me or ".lab" in p.parts or "build" in p.parts:
            continue
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        if TABLE_RE.search(text):
            offenders.append(str(p.relative_to(REPO)))
    assert offenders == [], offenders


def test_all_four_consumers_import_the_source_instead_of_carrying_a_copy():
    assert len(CONSUMERS) == 4, "the objective count is four; bk9 is the fourth and stays in the count"
    assert any("gpu-sim-bk9" in c for c in CONSUMERS)
    for rel in CONSUMERS:
        text = (REPO / rel).read_text()
        assert "from measure import" in text, rel
        assert "RESIDUAL_US" in text, rel
        assert not TABLE_RE.search(text), rel


def test_no_consumer_can_drift_because_each_follows_the_source():
    """THE anti-drift arm: change the one constant and every consumer's lookup moves with it. A
    private copy would keep returning the old value here -- which is exactly the failure that let a
    deleted table outlive its measurement."""
    sys.path.insert(0, str(REPO / "experiments" / "gpu-sim-8zqr"))
    sys.path.insert(0, str(REPO))
    import measure
    saved = measure.RESIDUAL_US
    try:
        measure.RESIDUAL_US = 1.281
        for rel in CONSUMERS:
            mod = _load(rel)
            assert mod.nearest_residual(262144) == 1.281, rel
    finally:
        measure.RESIDUAL_US = saved
    for rel in CONSUMERS:
        assert _load(rel).nearest_residual(262144) == 1.184, rel


def test_bk9s_record_names_the_source_rather_than_its_own_table():
    text = (REPO / "experiments" / "gpu-sim-bk9" / "compute_metrics.py").read_text()
    assert '"residual_us": RESIDUAL_US' in text
    assert '"residual_source": RESIDUAL_MEASURED_BY' in text
    assert "RESIDUAL_661.get" not in text
