"""gpu-sim-bbx5: the successor record's pin (see experiments/gpu-sim-bbx5).

xyy1 collapsed the ring price to steps*(alpha+hop_s); bch9's Pareto table and
elq2's base_winner were priced through the retired Python mirror, so on the
fixed tree their landed numbers are not reproducible. The successor record
carries the corrected table, the field-by-field delta and the byte pin of both
landed records. These tests are the pin:

  * the counts hang together without running the generators (fast);
  * the record regenerates byte-identically (the expensive half, the same
    idiom as tests/test_bch9.py).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "gpu-sim-bbx5"
RECORD = json.loads((EXP / "metrics.json").read_text())


class TestBbx5Record:
    def test_every_moved_field_is_listed_and_counted(self):
        for side in ("delta_vs_bch9", "delta_vs_elq2"):
            d = RECORD[side]
            assert d["n_moved"] == len(d["moved"]), side
            assert d["n_moved"] > 0, side

    def test_the_one_base_winner_flip_is_named(self):
        flips = RECORD["delta_vs_bch9"]["base_winner_flips"]
        assert len(flips) == 1, flips
        flip = flips[0]
        assert (flip["model"], flip["convention"], flip["batch"]) == (
            "llama3-8b", "ring all_to_all", 1)
        assert flip["old"] == "tp=5 pp=10 cp=16 dp=1 zero=0"
        assert flip["new"] == "tp=2 pp=20 cp=20 dp=1 zero=0"

    def test_the_aggregate_and_the_cross_check_are_the_measured_ones(self):
        assert RECORD["aggregate"]["worst_regret_pct_max"] == {
            "old": 3.3173, "new": 3.3176}
        assert RECORD["aggregate"]["n_rows_flipping_46"] == 6
        assert RECORD["aggregate"]["n_invariant"] == 6
        cross = RECORD["bch9_own_elq2_cross_check"]
        assert cross["n_mismatches"] == 1 and cross["mismatches"]

    def test_the_landed_records_are_pinned_by_bytes(self):
        import hashlib
        for rel, pin in RECORD["pins"].items():
            if rel.startswith("experiments/"):
                got = "sha256:" + hashlib.sha256(
                    (ROOT / rel).read_bytes()).hexdigest()
                assert got == pin, rel

    def test_the_record_regenerates_byte_identically(self):
        # the full pin: every stated number is the generator's output
        sys.path.insert(0, str(EXP))
        import verify
        assert verify.main() == 0
