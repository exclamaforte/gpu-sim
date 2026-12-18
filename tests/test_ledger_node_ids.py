"""Product-level ledger integrity guard (gpu-sim-oi4m).

Verifies that every row in tests/fs2y_ledger.json names a resolvable pytest
node. This is a PRODUCT test (it does not import or exec the checker), so it
can serve as a ledger target without being self-referential.
"""
import json
import unittest
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER_DIR = ROOT / "tests" / "fs2y_ledger.d"
LEDGER = ROOT / "tests" / "fs2y_ledger.json"
sys.path.insert(0, str(ROOT / "scripts"))
import ledger_rows  # noqa: E402


def _load_entries(root=ROOT):
    """Tracked ledger rows only (gpu-sim-w8sk): git ls-files, flat is_row_path rule."""
    root = Path(root)
    ledger_dir = root / "tests" / "fs2y_ledger.d"
    if ledger_dir.is_dir():
        entries = []
        for rel in ledger_rows.tracked_row_paths(root):
            entries.append(json.loads((root / rel).read_text()))
        return entries
    return json.loads((root / "tests" / "fs2y_ledger.json").read_text()).get("entries", [])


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

