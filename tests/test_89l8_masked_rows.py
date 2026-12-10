"""gpu-sim-89l8: the three rows the xggi loader fix exposed cannot regress silently.

xggi (21a8356d) stopped the loader reading tests/fs2y_ledger.d/tombstones.json as a row;
that let the append-only walk reach all 195 rows for the first time, and three failed --
7xo5_ypdk_verification, etof_retirement_check_bytes and 4j4u_close_audit_skip. Each has
its own bound row elsewhere, but this bead's liveness row binds ONE id, so this is the
single guard that fails if any of the three fixes regresses:

  1. the shared predicate: a metadata shard contributes NO row (ledger_shard_rows -> None),
     while a bare row and an {"entries": [...]} bundle still contribute their rows;
  2. etof: the bound test must assert the key is PRESENT before indexing it -- otherwise
     its own mutation is caught as a KeyError instead of an assertion (what vuoq refuses
     to certify), so the fix is pinned as source shape on purpose: running the mutation
     here would mutate the tree the suite is running in;
  3. 4j4u: the bound test must pass with BEADS_DIR AMBIENT, which is how every gate runs
     it. The test scrubs the child env and asserts the child carries no beads pointer, so
     calling it with the pointer set is the real condition, not a proxy for it.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import check_append_only as ca  # noqa: E402


def test_the_three_rows_cannot_regress():
    # 1. The shared predicate (the one piece of new code this bead adds).
    tomb = {"gpu-sim-br1l": {"covered_by": "pi-research-lab main b4a0f7ae3"}}
    assert ca.ledger_shard_rows(tomb) is None, \
        "a metadata shard must contribute no ledger row"
    row = {"name": "r", "test": "tests/x.py::t"}
    assert ca.ledger_shard_rows(row) == [row]
    assert ca.ledger_shard_rows({"entries": [row]}) == [row]

    # 2. etof: assert presence BEFORE the indexed access.
    src = (ROOT / "tests" / "test_8kjd_model_facts_clean.py").read_text()
    body = src.split("def test_expected_bytes_carry_the_list")[1].split("\n    def ")[0]
    assert 'assertIn("_retired_fact_blocks"' in body, \
        "the etof bound test must assert the key is present (vuoq: a KeyError certifies nothing)"
    assert body.index("assertIn(") < body.index("assertEqual("), \
        "the assertIn must come BEFORE the indexed access"

    # 3. 4j4u: the harness the test builds carries no beads pointer, even when the
    #    caller's env has one. _child_env() is the exact function the 4j4u test passes
    #    to its subprocess, and it asserts the scrub it claims to do.
    import test_4j4u_close_audit_skip as m
    ambient = {"BEADS_DIR": str(ROOT / ".beads"), "BD_LOCK_TIMEOUT_MS": "1", "PATH": "/bin"}
    assert m._child_env(ambient) == {"PATH": "/bin"}
