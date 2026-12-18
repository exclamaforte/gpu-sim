"""gpu-sim-zu6u: name fields by quantity, population and unit -- and prove the sigma field is a
SIGMA BY VALUE, not merely a renamed key.

1. `within_sigma_us` (56-cell corpus, one session, us) times LAUNCH_FACTOR equals the adjacent
   `launch_threshold_us` field; here the sigma exceeds the residual so the threshold is NOT the
   residual band.
2. The per-session dict is a dict of launch FLOORS (warm-minimum empty launches), not sigmas:
   its values recompute from rows_residual.jsonl, its minimum is RESIDUAL_US, and 5x it is not the
   corpus threshold. `session_sigma_us_by_session` is null WITH a note saying no pooled sigma
   exists for that population.
3. The qfgy mechanism sentence is re-derived per population from the committed rows: pair AFTER
   limb sigma binds, artifact corpus residual binds, BEFORE limb is null+note; admitted counts
   recompute from rows.
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "experiments" / "gpu-sim-6ofy"


def _load(rel, name):
    path = ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(mod)
    return mod


def _measure():
    return _load("experiments/gpu-sim-8zqr/measure.py", "zu6u_measure_under_test")


def _fresh_record():
    mod = _load("experiments/gpu-sim-6ofy/gen_metrics.py", "zu6u_gen_metrics_under_test")
    rec = mod.build_record()
    return rec, mod.dumps(rec)


def test_within_sigma_is_a_sigma_by_value_and_not_the_threshold():
    factor = float(_measure().LAUNCH_FACTOR)
    residual = float(_measure().RESIDUAL_US)
    rec, fresh = _fresh_record()
    assert fresh == (ART / "metrics.json").read_text(), (
        "the fresh derivation is not the committed metrics.json: regenerate with run.sh --measure")
    rows = rec["corpus_sizes"]
    assert rows
    for r in rows:
        assert "within_us" not in r, "the ambiguous name is back in corpus_sizes"
        sigma = r["within_sigma_us"]
        threshold = r["launch_threshold_us"]
        assert abs(sigma * factor - threshold) <= 1e-3, (
            "within_sigma_us is not a sigma by value: size %s sigma %r * factor %r != %r"
            % (r["size"], sigma, factor, threshold))
        assert sigma > residual, (r["size"], sigma, residual)
        assert threshold > factor * residual, (r["size"], threshold, factor * residual)
        assert r["within_sigma_unit"] == "us"
        pop = r["within_sigma_population"]
        assert "56-cell corpus" in pop and "cells.json" in pop and "one session" in pop, pop
        note = r["within_sigma_note"]
        assert "SIGMA" in note and "not a threshold" in note, note


def test_session_field_names_floors_and_missing_pooled_sigma_is_null_with_note():
    factor = float(_measure().LAUNCH_FACTOR)
    residual = float(_measure().RESIDUAL_US)
    rec, _ = _fresh_record()
    s = rec["session"]
    assert "session_floor_us_by_session" not in s, "the ambiguous old key is back"
    floors = s["session_launch_floor_us_by_session"]
    assert floors == {"0": 1.216, "1": 1.216, "2": 1.216, "3": 1.216, "4": 1.184}, floors

    # recompute the five per-session grid-1 floors independently from committed rows
    lines = [json.loads(l) for l in (ART / "rows_residual.jsonl").read_text().splitlines() if l.strip()]
    meta = lines[0]
    runs = [r for r in lines[1:] if r.get("kind") == "run" and r["grid"] == 1]
    per = {}
    for r in runs:
        trials = r["trials_ms"][meta["warm_launches"]:]
        if len(r["trials_ms"]) <= 2 * meta["warm_launches"]:
            trials = r["trials_ms"]
        per.setdefault(str(r["session"]), []).append(min(trials) * 1000.0)
    expect = {k: round(min(v), 4) for k, v in sorted(per.items())}
    assert floors == expect, (floors, expect)

    assert s["session_sigma_us_by_session"] is None, (
        "no pooled per-session sigma exists in rows_residual.jsonl; it must be null, not omitted")
    assert "NO POOLED PER-SESSION SIGMA" in s["session_sigma_note"]
    assert "FLOOR" in s["session_launch_floor_quantity"]
    assert "NOT a sigma" in s["session_launch_floor_quantity"]
    assert s["session_launch_floor_unit"] == "us"
    assert "grid 1x1" in s["session_launch_floor_population"]
    assert min(floors.values()) == residual
    assert abs(s["launch_floor_x5_us"] - factor * residual) <= 1e-3

    # floors are NOT sigmas: 5 x each floor does not equal the AF corpus threshold 6.405
    corpus_threshold = rec["corpus_sizes"][0]["launch_threshold_us"]
    assert all(abs(v * factor - corpus_threshold) > 0.1 for v in floors.values()), (
        floors, factor, corpus_threshold)


def test_qfgy_mechanism_is_derived_per_population_with_null_before_limb():
    factor = float(_measure().LAUNCH_FACTOR)
    rec, _ = _fresh_record()
    entry = next(c for c in rec["consumers"]["consumers"]
                 if c["path"] == "experiments/gpu-sim-qfgy/gen_metrics.py")
    assert "every session sigma here is larger" not in entry["why"], (
        "the wrong mechanism clause is back in qfgy's why text")
    mech = entry["mechanism"]
    pops = mech["populations"]
    after = pops["pair_after_limb"]
    corpus = pops["artifact_corpus"]
    before = pops["pair_before_limb"]

    assert after["binds"] == "sigma"
    assert after["session_sigma_us"] is not None
    assert abs(after["session_sigma_us"] * factor - after["threshold_us"]) <= 1e-5
    assert after["session_sigma_us"] > mech["residual_us"]

    assert corpus["binds"] == "residual"
    assert corpus["session_sigma_us"] is not None
    assert corpus["session_sigma_us"] < mech["residual_us"]
    assert abs(corpus["threshold_us"] - factor * mech["residual_us"]) <= 1e-6

    assert before["session_sigma_us"] is None and before["threshold_us"] is None
    assert before["binds"] is None
    assert "NO POOLED SIGMA" in before["session_sigma_note"]

    assert mech["statement"] in entry["why"]
    assert "THERE THE RESIDUAL BINDS" in mech["statement"]

    # recompute admitted_at_live_contract per population from committed rows
    specs = [
        ("pair_after_limb", "experiments/gpu-sim-qfgy/pair_20261206_after.jsonl", None, 11),
        ("artifact_corpus", "experiments/gpu-sim-u5r4/measured_rows_v2_sessionfloor.jsonl",
         "divergent_branch", 1),
        ("pair_before_limb", "experiments/gpu-sim-qfgy/pair_20261206_before.jsonl", None, 13),
    ]
    for key, rel, family, expect_n in specs:
        rows = [json.loads(l) for l in (ROOT / rel).read_text().splitlines() if l.strip()]
        if family:
            rows = [r for r in rows if r.get("family") == family]
        admitted = 0
        for r in rows:
            within = float(r.get("within_std_us") or 0.0)
            if r.get("family") in ("gemm_naive", "matmul"):
                thr = factor * mech["residual_us"]
            else:
                thr = (factor * max(within, mech["residual_us"])
                       if (within > 0 or mech["residual_us"] > 0) else 0.0)
            if float(r["kernel_us"]) > 0 and not r.get("grid_capped") and float(r["kernel_us"]) >= thr:
                admitted += 1
        assert admitted == pops[key]["admitted_at_live_contract"] == expect_n, (
            key, admitted, pops[key]["admitted_at_live_contract"], expect_n)
