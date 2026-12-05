"""Product-level ledger integrity guard (gpu-sim-oi4m).

Verifies that every row in tests/fs2y_ledger.json names a resolvable pytest
node. This is a PRODUCT test (it does not import or exec the checker), so it
can serve as a ledger target without being self-referential.
"""
import pytest
import json
import unittest
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER_DIR = ROOT / "tests" / "fs2y_ledger.d"
LEDGER = ROOT / "tests" / "fs2y_ledger.json"


def _load_entries():
    if LEDGER_DIR.is_dir():
        entries = []
        for fn in sorted(LEDGER_DIR.glob("*.json")):
            entries.append(json.loads(fn.read_text()))
        return entries
    return json.loads(LEDGER.read_text()).get("entries", [])


def _normalize(node):
    node = node.strip()
    if "::" in node:
        return node
    parts = node.split(".")
    if len(parts) == 2:
        return f"tests/{parts[0]}.py::{parts[1]}"
    if len(parts) == 3:
        return f"tests/{parts[0]}.py::{parts[1]}::{parts[2]}"
    return node


class TestLedgerNodeIds(unittest.TestCase):
    @pytest.mark.slow
    def test_all_rows_resolve(self):
        for entry in _load_entries():
            node = entry.get("test")
            if not node or node == "doc-only":
                continue
            target = _normalize(node)
            r = subprocess.run(
                [sys.executable, "-m", "pytest", "--collect-only", "-q", target],
                cwd=str(ROOT), capture_output=True, text=True, timeout=120,
            )
            assert r.returncode == 0, f"row {entry.get('name')!r}: {target} does not resolve"

