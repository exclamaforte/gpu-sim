#!/usr/bin/env python3
"""gpu-sim-fl42: the record re-derives and labels the 4r9k change (24/24 BEFORE -> 20/24 live)."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "experiments" / "gpu-sim-fl42"
ART4 = ROOT / "experiments" / "gpu-sim-4r9k"


def _record():
    return json.loads((ART / "metrics.json").read_text())


def test_record_is_reproducible_and_states_the_moved_cells_and_labelled_before():
    rec = _record()
    assert rec["bead"] == "gpu-sim-fl42"
    lc = rec["live_contract"]
    assert lc["residual_us"] == 1.184 and lc["compute_bound_threshold_us"] == 5.92
    assert "nearest_residual(size)" in lc["residual_source"]
    assert lc["tolerance_us"] == 1e-9
    assert "dead" in lc["dead_import"] and "removed" in lc["dead_import"]
    mg = rec["measured_gemm"]
    assert (mg["n_specs"], mg["live_usable"], mg["superseded_deleted_table_usable"]) == (24, 20, 24)
    assert mg["live_ratio"] == "20/24" and mg["superseded_deleted_table_ratio"] == "24/24"
    assert mg["old_gate_usable"] == 0
    # old number stays labelled as the deleted size table's output (6ofy's BEFORE-row pattern)
    assert mg["superseded_deleted_table_label"].startswith("BEFORE (superseded deleted size table): 24/24")
    assert "NOT the live contract" in mg["superseded_deleted_table_label"]
    assert mg["moved_count"] == 4 and mg["moved_cells"]
    assert [m["build_idx"] for m in mg["moved_cells"]] == [0, 1, 2, 3]
    for m in mg["moved_cells"]:
        assert m["live_usable"] is False and m["superseded_usable"] is True
        assert m["live_rejection_reason"] == "below_threshold"
        assert m["kernel_us"] < m["threshold_live_us"]
        assert m["kernel_us"] >= m["threshold_superseded_deleted_table_us"]
        assert "below the live threshold" in m["why"] and "deleted size table" in m["why"]
        assert m["threshold_live_us"] == 5.92
        assert m["threshold_superseded_deleted_table_us"] == 0.39
    # AC3 counts re-derived and unchanged for the 16kb corpus
    ac3 = rec["ac3_rederivation"]
    assert ac3["1jf_corpus"] == {"total": 807, "usable_old": 673, "usable_new": 400, "flips": 273}
    assert ac3["8zqr_powered"] == {"total": 539, "usable_old": 430, "usable_new": 289, "flips": 141}
    assert ac3["8zqr_16kb_strided_read"] == {
        "total": 38, "old_rejected": 38, "new_rejected": 38, "unchanged_rejected": True}


def test_gen_metrics_verify_is_green_and_raw_rows_have_no_stored_residual_admission_column():
    raw = [json.loads(l) for l in (ART4 / "measured_gemm.jsonl").read_text().splitlines() if l.strip()]
    assert len(raw) == 24
    for r in raw:
        assert "residual_us" not in r
        for key in ("stored_residual_us_provenance_only", "stored_threshold_us_provenance_only",
                    "stored_grid_capped_provenance_only", "stored_target_usable_provenance_only"):
            assert key in r, key
    r = subprocess.run([sys.executable, str(ART / "gen_metrics.py"), "--check"],
                       capture_output=True, text=True, timeout=60, cwd=str(ROOT))
    assert r.returncode == 0, (r.stdout, r.stderr)
    # the written transcript is the record's own summary
    out = (ART / "output.log").read_text()
    assert "LIVE usable = 20/24" in out and "BEFORE (superseded deleted size table)" in out
    assert "moved cells (4):" in out and "build_idx=0" in out


def test_findings_decimals_and_moved_cells_are_in_the_record():
    metrics_text = (ART / "metrics.json").read_text()
    prose = (ART / "FINDINGS.md").read_text()
    decimals = sorted(set(re.findall(r"\d+\.\d+", prose)))
    assert decimals, "FINDINGS.md carries no numbers at all"
    missing = [d for d in decimals if d not in metrics_text]
    assert not missing, f"FINDINGS.md states numbers absent from metrics.json: {missing}"
    for token in ("build_idx", "0", "1", "2", "3"):
        assert token in prose
    assert "BEFORE" in prose and "20/24" in prose and "24/24" in prose


def test_4r9k_own_record_is_regenerated_with_live_20_and_labelled_before_24():
    rec = json.loads((ART4 / "metrics.json").read_text())
    assert rec["bead"] == "gpu-sim-4r9k"
    assert rec["old_gate_usable"] == 0 and rec["new_gate_usable"] == 20
    assert rec["superseded_deleted_table_usable"] == 24
    assert rec["superseded_deleted_table_label"].startswith(
        "BEFORE (superseded deleted size table): 24/24")
    assert "NOT the live contract" in rec["superseded_deleted_table_label"]
    assert [m["build_idx"] for m in rec["moved_cells"]] == [0, 1, 2, 3]
    assert all(m["why"] and m["live_rejection_reason"] == "below_threshold"
               for m in rec["moved_cells"])
    assert "400/807" in rec["ac3_rerun"]["1jf_corpus"]
    assert "289/539" in rec["ac3_rerun"]["8zqr_powered"]
    assert "38/38" in rec["ac3_rerun"]["8zqr_16kb_strided_read"]
    r = subprocess.run(["bash", str(ART4 / "run.sh"), "--verify"], capture_output=True,
                       text=True, timeout=120, cwd=str(ROOT))
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "LIVE usable 20/24" in r.stdout and "BEFORE (superseded deleted size table) 24/24" in r.stdout
