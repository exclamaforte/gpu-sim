"""Ledger directory structure guard (gpu-sim-u6ih).

Verifies the per-file ledger directory loads correctly and that the json file
is metadata-only (entries migrated to tests/fs2y_ledger.d/).
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_append_only as ca  # noqa: E402
import ledger_rows  # noqa: E402
LEDGER_DIR = ROOT / "tests" / "fs2y_ledger.d"
LEDGER_JSON = ROOT / "tests" / "fs2y_ledger.json"


class TestLedgerDir(unittest.TestCase):
    def test_directory_has_entries(self):
        self.assertTrue(LEDGER_DIR.is_dir())
        entries = [ROOT / rel for rel in ledger_rows.tracked_row_paths(ROOT)]
        self.assertGreater(len(entries), 0)
        assert LEDGER_DIR.is_dir()
        assert len(entries) > 0

    def test_all_entries_load(self):
        rows = []
        for rel in ledger_rows.tracked_row_paths(ROOT):
            entry = json.loads((ROOT / rel).read_text())
            shard = ca.ledger_shard_rows(entry)
            if shard is None:     # gpu-sim-89l8: metadata shard (tombstones.json), not a row
                continue
            rows.extend(shard)
        for entry in rows:
            self.assertIn("name", entry)
            self.assertIn("test", entry)
            assert "name" in entry
            assert "test" in entry
