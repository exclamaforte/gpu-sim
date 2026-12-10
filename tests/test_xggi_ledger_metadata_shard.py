"""gpu-sim-xggi: the append-only loader must not read metadata shards as rows.

936e7134 added tests/fs2y_ledger.d/tombstones.json (keyed by bead id, no
`name`/`test`). check_append_only.load_ledger_entries() parsed every *.json as
a row, so EVERY replay failed with "ledger row '?': missing 'test' field" --
a whole-gate failure caused by a file that is not a ledger row at all.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_append_only as ca  # noqa: E402


class TestLedgerMetadataShard(unittest.TestCase):
    def test_a_tombstone_shard_and_an_entries_bundle_are_not_rows(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "tests" / "fs2y_ledger.d"
            d.mkdir(parents=True)
            (d / "real.json").write_text(json.dumps(
                {"name": "r", "test": "tests/x.py::t"}))
            (d / "tombstones.json").write_text(json.dumps(
                {"gpu-sim-x": {"covered_by": "harness main", "fate": "moved"}}))
            (d / "bundle.json").write_text(json.dumps(
                {"entries": [{"name": "b", "test": "tests/y.py::t"}]}))
            entries = ca.load_ledger_entries(td)
        # The metadata shard must contribute NO entry.  A loader that appends it
        # makes this [..., None] (and len 3) -- which is exactly what mutation
        # append_only_metadata_shards does, so the row kills on the append, not on
        # a filter that silently hides it.
        self.assertEqual(len(entries), 2)
        self.assertEqual([e.get("name") for e in entries], ["b", "r"])

    def test_a_malformed_row_still_fails_by_name(self):
        """Polarity 2, owed on this land (probed at 8c72c441; gpu-sim-xggi / gj6k).

        Skipping metadata must not become silence: a shard that carries a `name` but no
        `test` is a BROKEN ROW, so the walk must still reach it and fail NAMING it. A
        loader that skipped "whatever does not look like a row" would hide exactly the
        defect this bead fixed, which is why the second polarity is pinned here.
        """
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "tests" / "fs2y_ledger.d"
            d.mkdir(parents=True)
            (d / "broken.json").write_text(json.dumps(
                {"name": "broken", "state": "passing"}))  # a row with no 'test'
            os.symlink(ROOT / "scripts", Path(td) / "scripts")
            errors = ca.check_ledger_test_ids(td, only_rows=["no_such_row"])
        self.assertTrue(
            any("ledger row 'broken': missing 'test' field" in e for e in errors),
            "a malformed row must fail by name, not be filtered out; got: %r" % (errors,))


if __name__ == "__main__":
    unittest.main()
