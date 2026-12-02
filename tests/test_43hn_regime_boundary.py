"""gpu-sim-43hn: the regime the enforce test may assert, and the table that shows it.

The bead's question was "how does the model price cross-rank contention". The measured answer
is that the ncclAllReduce path never produces it: one collective records one collective entry,
so nr changes the model's log-n and the enforcer's per-rank bytes, NOT the number of concurrent
transfers. These tests bind that answer to what is committed, so a later edit cannot quietly
turn "unexercised" into a contention claim (or the reverse).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "gpu-sim-43hn"


def table():
    return json.loads((EXP / "contention_table.json").read_text())


def test_table_is_the_full_grid_and_every_sample_is_zero():
    """72 rows = 8 shapes x 3 rank counts x 3 samples, all at delta 0.00%."""
    rows = table()["rows"]
    assert len(rows) == 72, f"expected 72 rows, found {len(rows)}"
    shapes = sorted({r["N"] for r in rows})
    nranks = sorted({r["nranks"] for r in rows})
    assert shapes == [1 << s for s in range(20, 28)], shapes
    assert nranks == [2, 4, 8], nranks
    per_cell = {}
    for r in rows:
        per_cell.setdefault((r["N"], r["nranks"]), 0)
        per_cell[(r["N"], r["nranks"])] += 1
    assert set(per_cell.values()) == {3}, per_cell
    worst = max(abs(r["sample_delta_pct"]) for r in rows)
    # The enforced time is quantised by the calendar, so a few cells sit at 0.0033% rather
    # than exactly 0.  What the regime claims is that nothing CONTENDED: two orders of
    # magnitude below the 5% tolerance the enforce test uses, not "exactly equal".
    assert worst < 0.01, (
        f"a contended cell appeared (worst |delta| {worst}%); the regime boundary in "
        f"metrics.json says the NCCL path is single-collective")
    m = json.loads((EXP / "metrics.json").read_text())
    assert abs(m["max_delta_pct"] - round(worst, 4)) < 1e-9, (
        f"metrics says max_delta_pct {m['max_delta_pct']} but the table's worst cell is {worst}")


def test_every_row_is_one_collective():
    """The whole point: nr changes bytes and log-n, not the number of transfers."""
    for r in table()["rows"]:
        assert r["grank"] == 0, f"row {r} recorded a collective other than grank 0"
        assert r["enforced_s"] > 0 and r["predicted_s"] > 0, r


def test_the_regime_gate_exists_in_the_enforce_test():
    """The regime is ASSERTED where the collectives are, not only here."""
    src = (ROOT / "tests" / "test_3v6d3_nccl_enforce.py").read_text()
    assert "def test_single_collective_regime_boundary" in src
    assert 'rec.get("grank") == 0' in src


def test_the_fabric_proof_is_a_different_test_file():
    """Contention IS proven -- on the fabric substrate, not through NCCL."""
    src = (ROOT / "tests" / "test_3v6d2_contention.py").read_text()
    assert src.count("def test_") >= 4, "the fabric-level contention proof lost tests"


def test_metrics_does_not_claim_contention_was_observed():
    m = json.loads((EXP / "metrics.json").read_text())
    assert m["contention_observed"] is False
    assert "single-collective" in m["regime"], m["regime"]
    assert "gate" in m, "metrics.json must carry a gate citation"
