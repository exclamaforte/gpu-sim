"""gpu-sim-uei5: the slice's record must be DERIVED from its sub-records, not restated.

The bead is a science re-derivation, so the failure mode that matters is a record that agrees with
itself: numbers typed into experiments/gpu-sim-uei5/metrics.json that no longer follow from the two
artifacts the branch produced. These arms recompute the derivation and refuse a record that has
drifted, plus the invariant that makes the derivation a measurement -- a sub-record that stops
satisfying it must be refused rather than averaged in.
"""
import importlib.util
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "experiments" / "gpu-sim-uei5"


def _module():
    spec = importlib.util.spec_from_file_location("uei5_gen_metrics", ART / "gen_metrics.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _record():
    return json.loads((ART / "metrics.json").read_text())


def test_the_committed_record_is_exactly_what_the_sub_records_derive():
    rec, problems = _module().derive()
    assert problems == [], problems
    assert rec == _record(), "the committed record is not what the sub-records derive"


def test_the_ratio_moved_up_by_the_measured_amount_and_the_mover_is_named():
    rec = _record()
    assert abs(rec["ratio_delta_enforced"] - 0.01625051776651254) <= 1e-12, rec["ratio_delta_enforced"]
    assert rec["ratio_pct_change"] > 3.0, rec["ratio_pct_change"]
    assert rec["mover_bead"] == "gpu-sim-xyy1", rec["mover_bead"]
    # the cited land must RESOLVE: a named mover that no commit backs is the claim this bead
    # exists to avoid.
    out = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-t", rec["mover_land"]],
                         capture_output=True, text=True)
    assert out.stdout.strip() == "commit", (rec["mover_land"], out.stdout, out.stderr)


def test_the_legacy_arm_still_reproduces_ae2v_bit_for_bit():
    rec = _record()
    assert rec["legacy_ratio_bit_identical_to_ae2v"] == 1
    hkkh = json.loads((ROOT / "experiments" / "gpu-sim-hkkh" / "metrics.json").read_text())
    assert abs(hkkh["ratio_legacy_model"] - 0.8151611326521709) <= 1e-12, hkkh["ratio_legacy_model"]


def test_the_count_artifact_carries_a_floor_and_no_live_count():
    hyhk = json.loads((ROOT / "experiments" / "gpu-sim-hyhk" / "metrics.json").read_text())
    assert "tests_passed" not in hyhk, sorted(hyhk)
    assert hyhk["tests_passed_floor"] >= 1, hyhk["tests_passed_floor"]


def test_a_sub_record_that_breaks_an_invariant_is_refused_not_averaged_in(tmp_path, monkeypatch):
    """The positive arm: doctor hkkh's record so its halves invariant fails, and derive() must
    refuse to produce a record at all -- a record that silently absorbed it would still look sane."""
    mod = _module()
    h = json.loads((ROOT / "experiments" / "gpu-sim-hkkh" / "metrics.json").read_text())
    h["a6_item1_halves"] = False
    (tmp_path / "hkkh.json").write_text(json.dumps(h))
    (tmp_path / "hyhk.json").write_text(
        (ROOT / "experiments" / "gpu-sim-hyhk" / "metrics.json").read_text())
    monkeypatch.setattr(mod, "HKKH", tmp_path / "hkkh.json")
    monkeypatch.setattr(mod, "HYHK", tmp_path / "hyhk.json")
    rec, problems = mod.derive()
    joined = " | ".join(problems)
    assert "halves invariant" in joined, problems
    assert rec["sub_records_agree_with_this_derivation"] == 0, rec
