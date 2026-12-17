"""gpu-sim-fl42: 4r9k admission/thresholds re-derived from kernel_us / within_std_us / size.

Two paths: the synthetic plant discriminates the old stored-residual gate from the live contract
(nearest_residual(size) = RESIDUAL_US = 1.184 us), and the committed-record arms re-derive every
threshold/admission and the AC3 counts from the raw columns with tolerance, asserting the stored
residual column is provenance-only and cannot move admission.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "gpu-sim-8zqr"))
sys.path.insert(0, str(ROOT / "experiments" / "gpu-sim-4r9k"))
import measure as M  # noqa: E402
from scripts.grid_limits import grid_capped  # noqa: E402
from gen_ac3 import old_usable, new_usable  # noqa: E402
import gen_decision_table  # noqa: E402

ART = ROOT / "experiments" / "gpu-sim-4r9k"
COMPUTE_BOUND = ("gemm_naive", "matmul")


def _synthetic_matmul_row():
    # kernel_us=4.0 falls between the old gate's bar (5*max(within=0.5, stored residual 0.004)=2.5,
    # accepted) and the live compute-bound bar (5*nearest_residual(size)=5.92, rejected):
    # the stored residual was the deleted table's value, NOT the live contract.
    return {
        "family": "matmul",
        "size": 262144,
        "kernel_us": 4.0,
        "within_std_us": 0.5,
        "residual_us": 0.004,  # legacy column on the external corpora; BEFORE only
        "grid": [1, 1, 1],
        "grid_capped": False,
    }


def _live_threshold(row):
    kernel_us = row.get("kernel_us_total", row["kernel_us"])
    within = row["within_std_us"]
    residual = M.nearest_residual(row["size"])
    compute_bound = row.get("family", "") in COMPUTE_BOUND
    if compute_bound and residual > 0:
        threshold = M.LAUNCH_FACTOR * residual
    else:
        threshold = M.LAUNCH_FACTOR * max(within, residual) if (within > 0 or residual > 0) else 0.0
    gc = bool(grid_capped(row["grid"])) if "grid" in row else bool(row.get("grid_capped"))
    usable = (kernel_us >= threshold) and (not gc) and (kernel_us > 0)
    return residual, threshold, gc, usable


def test_plant_flips_under_old_vs_new_live():
    row = _synthetic_matmul_row()
    assert old_usable(row) is True, "old gate accepted via the deleted table's stored residual"
    assert new_usable(row, "matmul") is False, "live contract rejects kernel_us 4.0 < 5.92"
    # live threshold is derived from size, and the old stored residual cannot change it
    _, thr, _, usable = _live_threshold(row)
    assert abs(thr - 5.92) < 1e-9
    assert usable is False


def test_committed_live_rule_moves_real_corpus_to_400_of_807():
    jf_rows = json.loads((ROOT / "experiments/gpu-sim-1jf/metrics.json").read_text())["rows"]
    old = sum(1 for r in jf_rows if old_usable(r))
    new = sum(1 for r in jf_rows if new_usable(r, r.get("family", "")))
    flips = sum(1 for r in jf_rows if old_usable(r) != new_usable(r, r.get("family", "")))
    assert (len(jf_rows), old, new, flips) == (807, 673, 400, 273)


def test_decision_table_thresholds_are_rederived_from_inputs_with_tolerance():
    raw = [json.loads(l) for l in (ART / "measured_gemm.jsonl").read_text().splitlines() if l.strip()]
    table = json.loads((ART / "decision_table.json").read_text())
    assert table["n_specs"] == len(raw) == 24
    assert table["live_usable"] == 20
    assert table["superseded_deleted_table_usable"] == 24
    assert table["old_gate_usable"] == 0
    assert [c["build_idx"] for c in table["moved_cells"]] == [0, 1, 2, 3]
    assert all(c["live_usable"] is False and c["superseded_usable"] is True
               and c["live_rejection_reason"] == "below_threshold"
               for c in table["moved_cells"])
    assert len(table["rows"]) == len(raw)
    for r, out in zip(raw, table["rows"]):
        # stored residual_us is deleted/renamed provenance-only in the raw row
        assert "residual_us" not in r
        assert "stored_residual_us_provenance_only" in r
        assert all(k.endswith("_provenance_only") for k in
                   ("stored_threshold_us_provenance_only", "stored_grid_capped_provenance_only",
                    "stored_target_usable_provenance_only") if k in r)
        residual, threshold, gc, usable = _live_threshold(r)
        assert abs(out["live_residual_us"] - residual) <= 1e-12
        assert abs(out["live_threshold_us"] - threshold) <= 1e-9
        assert abs(out["live_threshold_us"] - 5.0 * M.RESIDUAL_US) <= 1e-9, out
        assert out["live_grid_capped"] == gc
        assert out["live_usable"] == usable
        # shared gate function agrees within tolerance and ignores stored residual provenance
        gu, gthr, ggc, greason = M.gate_decision(r)
        assert abs(gthr - threshold) <= 1e-9 and gu == usable and ggc == gc
        assert greason == out["live_rejection_reason"]
        for mutated in (dict(r, stored_residual_us_provenance_only=999.0),
                        dict(r, residual_us=999.0)):
            assert M.gate_decision(mutated)[:3] == (gu, gthr, ggc)
    # generator's own re-derivation equals the committed table
    assert gen_decision_table.build() == table


def test_ac3_table_is_rederived_from_rows_and_live_contract():
    table = json.loads((ART / "ac3_table.json").read_text())
    stagec = [json.loads(l) for l in
              (ROOT / "experiments/gpu-sim-8zqr/measured_stageC.jsonl").read_text().splitlines()
              if l.strip()]
    kb16 = [r for r in stagec if r.get("size") == 16384]
    powered = [json.loads(l) for l in
               (ROOT / "experiments/gpu-sim-8zqr/powered_rows.jsonl").read_text().splitlines()
               if l.strip()]
    jf = json.loads((ROOT / "experiments/gpu-sim-1jf/metrics.json").read_text())["rows"]

    def counts(rows):
        old = new = flips = 0
        for r in rows:
            k = r.get("kernel_us_total", r["kernel_us"])
            within = r["within_std_us"]
            cb = r.get("family", "") in COMPUTE_BOUND
            gc = bool(grid_capped(r["grid"])) if "grid" in r else bool(r.get("grid_capped"))
            othr = (M.LAUNCH_FACTOR * max(within, r["residual_us"])
                    if (within > 0 or r["residual_us"] > 0) else 0.0)
            lres = M.nearest_residual(r["size"])
            lthr = (M.LAUNCH_FACTOR * lres if (cb and lres > 0)
                    else (M.LAUNCH_FACTOR * max(within, lres) if (within > 0 or lres > 0) else 0.0))
            o = (k >= othr) and (not gc) and (k > 0)
            n = (k >= lthr) and (not gc) and (k > 0)
            old += int(o)
            new += int(n)
            flips += int(o != n)
        return len(rows), old, new, flips

    kb16_rej_old = sum(1 for r in kb16 if not old_usable(r))
    kb16_rej_new = sum(1 for r in kb16 if not new_usable(r, r.get("family", "")))
    assert (len(kb16), kb16_rej_old, kb16_rej_new) == (38, 38, 38)
    assert table["8zqr_16kb_strided_read"] == {
        "total": 38, "old_rejected": 38, "new_rejected": 38, "unchanged_rejected": True}
    p_total, p_old, p_new, p_flips = counts(powered)
    assert (p_total, p_old, p_new, p_flips) == (539, 430, 289, 141)
    assert table["8zqr_powered"] == {
        "total": 539, "usable_old": 430, "usable_new": 289, "flips": 141}
    j_total, j_old, j_new, j_flips = counts(jf)
    assert (j_total, j_old, j_new, j_flips) == (807, 673, 400, 273)
    assert table["1jf_corpus"] == {
        "total": 807, "usable_old": 673, "usable_new": 400, "flips": 273}
