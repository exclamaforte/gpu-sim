"""gpu-sim-7dwe: fl42's three non-blocking doc/code nits stay fixed.

1. experiments/gpu-sim-fl42/FINDINGS.md names the actual count (4) of tests in
   tests/test_fl42_4r9k_record.py.
2. experiments/gpu-sim-fl42/gen_metrics.py has no tautological trailing conjunct
   in its usable assertion (the real out["usable"] == d["live_usable"] check stays).
3. gen_decision_table.py is described as rewritten (it existed on main; gen_metrics.py
   is the new file), not new, in 6ofy's scanner/inventory/record and the FINDINGS docs.

R1-clean: reads committed bytes only; no live harness, bd, GPU or network.
"""
import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FL42 = ROOT / "experiments" / "gpu-sim-fl42"
SIX = ROOT / "experiments" / "gpu-sim-6ofy"
DECISION_CONSUMER = "experiments/gpu-sim-4r9k/gen_decision_table.py"


def test_fl42_three_nits_stay_fixed():
    findings = (FL42 / "FINDINGS.md").read_text()
    # nit 1: FINDINGS count matches the test file's actual test functions (4).
    test_src = (ROOT / "tests" / "test_fl42_4r9k_record.py").read_text()
    n_tests = len(re.findall(r"^def test_", test_src, re.M))
    assert n_tests == 4, n_tests
    assert "`tests/test_fl42_4r9k_record.py` (4 tests)" in findings
    assert "`tests/test_fl42_4r9k_record.py` (3 tests)" not in findings

    # nit 2: the tautological trailing conjunct is gone; the real comparison remains.
    gm = (FL42 / "gen_metrics.py").read_text()
    assert 'and out["usable"] == out["usable"]' not in gm
    assert 'assert out["usable"] == d["live_usable"], (i, d, out)' in gm
    for node in ast.walk(ast.parse(gm)):
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.BoolOp):
            for value in node.test.values:
                if (isinstance(value, ast.Compare) and len(value.ops) == 1
                        and isinstance(value.ops[0], ast.Eq)
                        and ast.dump(value.left) == ast.dump(value.comparators[0])):
                    raise AssertionError("tautological conjunct in assert: " + ast.dump(value))

    # nit 3: gen_decision_table.py is rewritten (not new) in both FINDINGS and the
    # regenerated 6ofy consumer inventory/record.
    assert "(new) publishes `decision_table.json`" not in findings
    assert "(rewritten by gpu-sim-fl42; it existed" in findings
    assert "the rewritten\n`4r9k/gen_decision_table.py` and the new `4r9k/gen_metrics.py`" in findings
    assert "and the new\n`4r9k/gen_decision_table.py`" not in findings
    six_findings = (SIX / "FINDINGS.md").read_text()
    assert "a new `gen_decision_table.py`" not in six_findings
    assert "the rewritten `gen_decision_table.py`" in six_findings

    scanner = (SIX / "scan_consumers.py").read_text()
    assert "NEW production consumer in gpu-sim-fl42: it publishes decision_table.json" not in scanner
    assert ("REWRITTEN production consumer in gpu-sim-fl42: gen_decision_table.py existed on main"
            in scanner)

    consumers_bytes = (SIX / "consumers.json").read_bytes()
    consumers = json.loads(consumers_bytes)
    entry = next(c for c in consumers["consumers"] if c["path"] == DECISION_CONSUMER)
    assert entry["why"].startswith(
        "REWRITTEN production consumer in gpu-sim-fl42: gen_decision_table.py existed on main")
    assert "NEW production consumer" not in entry["why"]

    record = json.loads((SIX / "metrics.json").read_text())
    rec_entry = next(c for c in record["consumers"]["consumers"] if c["path"] == DECISION_CONSUMER)
    assert rec_entry["why"] == entry["why"]
    assert record["consumers"]["sha256"] == hashlib.sha256(consumers_bytes).hexdigest()
