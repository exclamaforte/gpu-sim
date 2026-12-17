#!/usr/bin/env python3
"""gpu-sim-4r9k record: admission/thresholds re-derived under the LIVE contract (gpu-sim-fl42).

The original 4r9k analysis read a STORED residual_us column from measured_gemm.jsonl (the deleted
size table's 0.078 value read as us -> 5*0.078 = 0.39 us bar), reporting 24/24 usable.  Under the
live contract the residual is re-derived from the row's size via measure.nearest_residual(size)
(RESIDUAL_US = 1.184 us), the compute-bound bar is 5.92 us, and the same 24 rows are 20/24 usable:
four cells (build_idx 0-3) move, because their kernel_us is below the live bar.  The deleted
table's 24/24 stays labelled BEFORE (6ofy's pattern), never silently replaced by 20/24.

`run.sh --measure` regenerates decision_table.json + ac3_table.json (from gen_decision_table.py /
gen_ac3.py) and metrics.json + output.log (from this generator).  `--verify` checks all of them.
"""
import argparse
import difflib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "gpu-sim-8zqr"))

import measure as M  # noqa: E402
from scripts.grid_limits import grid_capped  # noqa: E402

MEASURED = HERE / "measured_gemm.jsonl"
COMMITTED = HERE / "decision_table.json"
AC3 = HERE / "ac3_table.json"
METRICS = HERE / "metrics.json"
OUTPUT = HERE / "output.log"
TOL_US = 1e-9
COMPUTE_BOUND = ("gemm_naive", "matmul")
PROVENANCE_KEYS = (
    "stored_residual_us_provenance_only",
    "stored_threshold_us_provenance_only",
    "stored_grid_capped_provenance_only",
    "stored_target_usable_provenance_only",
)


def _threshold(within, residual, compute_bound):
    if compute_bound and residual > 0:
        return M.LAUNCH_FACTOR * residual
    return M.LAUNCH_FACTOR * max(within, residual) if (within > 0 or residual > 0) else 0.0


def _reason(kernel_us, threshold, gc):
    if kernel_us >= threshold and (not gc) and kernel_us > 0:
        return "accepted"
    if kernel_us <= 0:
        return "non_positive_kernel"
    if gc:
        return "grid_capped"
    if kernel_us < threshold:
        return "below_threshold"
    return "unknown"


def build_record():
    raw = [json.loads(l) for l in MEASURED.read_text().splitlines() if l.strip()]
    assert len(raw) == 24, len(raw)
    decision = json.loads(COMMITTED.read_text())
    ac3 = json.loads(AC3.read_text())
    assert len(decision["rows"]) == len(raw)

    live_usable = 0
    before_usable = 0
    old_gate_usable = 0
    moved = []
    for i, (r, d) in enumerate(zip(raw, decision["rows"])):
        assert "residual_us" not in r, i
        for key in PROVENANCE_KEYS:
            assert key in r, (i, key)
        kernel_us = r["kernel_us"]
        within = r["within_std_us"]
        cb = r["family"] in COMPUTE_BOUND
        residual = M.nearest_residual(r["size"])
        threshold = _threshold(within, residual, cb)
        gc = bool(grid_capped(r["grid"]))
        usable = (kernel_us >= threshold) and (not gc) and (kernel_us > 0)
        reason = _reason(kernel_us, threshold, gc)
        assert abs(d["live_residual_us"] - residual) <= 1e-12, i
        assert abs(d["live_threshold_us"] - threshold) <= TOL_US, i
        assert d["live_grid_capped"] == gc and d["live_usable"] == usable, i
        assert d["live_rejection_reason"] == reason, i
        gu, gthr, ggc, greason = M.gate_decision(r)
        assert gu == usable and ggc == gc and greason == reason, i
        assert abs(gthr - threshold) <= TOL_US, i
        assert M.gate_decision(dict(r, stored_residual_us_provenance_only=999.0)) == (
            gu, gthr, ggc, greason), i
        stored = r["stored_residual_us_provenance_only"]
        before_thr = _threshold(within, stored, cb)
        before = (kernel_us >= before_thr) and (not gc) and (kernel_us > 0)
        assert abs(d["superseded_deleted_table_threshold_us"] - before_thr) <= TOL_US, i
        assert d["superseded_deleted_table_usable"] == before, i
        live_usable += int(usable)
        before_usable += int(before)
        old_gate_usable += int(bool(r["stored_target_usable_provenance_only"]))
        if before != usable:
            assert d["moved"], i
            moved.append({
                "build_idx": r["build_idx"],
                "family": r["family"],
                "size": r["size"],
                "block": r["block"],
                "grid": r["grid"],
                "kernel_us": kernel_us,
                "within_std_us": within,
                "stored_residual_us_provenance_only": stored,
                "threshold_superseded_deleted_table_us": before_thr,
                "threshold_live_us": threshold,
                "superseded_usable": before,
                "live_usable": usable,
                "live_rejection_reason": reason,
                "why": ("kernel_us %s us is below the live threshold LAUNCH_FACTOR*nearest_residual(size)"
                        " = %s us; the superseded deleted size table's stored residual %s us gave a %s us"
                        " bar, which this row cleared"
                        % (kernel_us, threshold, stored, before_thr)),
            })
    assert live_usable == 20 and before_usable == 24 and old_gate_usable == 0, (
        live_usable, before_usable, old_gate_usable)
    assert [m["build_idx"] for m in moved] == [0, 1, 2, 3], moved
    assert all(m["live_rejection_reason"] == "below_threshold" for m in moved)
    assert ac3["1jf_corpus"] == {"total": 807, "usable_old": 673, "usable_new": 400, "flips": 273}
    assert ac3["8zqr_powered"] == {"total": 539, "usable_old": 430, "usable_new": 289, "flips": 141}
    assert ac3["8zqr_16kb_strided_read"] == {
        "total": 38, "old_rejected": 38, "new_rejected": 38, "unchanged_rejected": True}

    moved_stored = ", ".join("%g" % v for v in
                             sorted({m["stored_residual_us_provenance_only"] for m in moved}))
    moved_before_thr = ", ".join("%g" % v for v in
                                 sorted({m["threshold_superseded_deleted_table_us"] for m in moved}))
    record = {
        "bead": "gpu-sim-4r9k",
        "contract": {
            "residual_us": M.RESIDUAL_US,
            "residual_source": ("experiments/gpu-sim-8zqr/measure.py:nearest_residual(size) "
                                "(RESIDUAL_US = %.3f us)" % M.RESIDUAL_US),
            "launch_factor": M.LAUNCH_FACTOR,
            "compute_bound_threshold_us": M.LAUNCH_FACTOR * M.RESIDUAL_US,
            "rule": ("compute-bound families: threshold = LAUNCH_FACTOR * nearest_residual(size); "
                     "otherwise threshold = LAUNCH_FACTOR * max(within_std_us, nearest_residual(size)); "
                     "usable iff kernel_us > 0 and kernel_us >= threshold and not grid_capped(grid)"),
            "tolerance_us": TOL_US,
            "stored_residual_column_status": (
                "stored residual_us DELETED from measured_gemm.jsonl and replaced by "
                + ", ".join(PROVENANCE_KEYS) + " (provenance only; never read by live admission)"),
        },
        "reproduction": {
            "family": "gemm_naive",
            "n_specs": len(raw),
            "usable_before_fix": 0,
            "usable_after_fix": live_usable,
            "root_cause_1": ("grid_capped used problem_size/block_size proxy instead of actual grid "
                             "(all gemm rows rejected at large sizes)"),
            "root_cause_2": ("threshold=5*max(within_std_us,residual) with within_std_us inflated by "
                             "clock-boosted empty baseline; compute-bound kernels need residual-based "
                             "threshold (live residual = nearest_residual(size))"),
            "fix": ("family-aware: for compute_bound families threshold=5*nearest_residual(size); "
                    "grid_capped uses actual grid from spec; gpu-sim-fl42 re-derives admission from "
                    "kernel_us / within_std_us / size and labels the stored columns provenance-only"),
        },
        "gate": "n/a (analysis of GPU-measured rows; live admission re-derived on CPU)",
        "decision_table": "experiments/gpu-sim-4r9k/decision_table.json",
        "old_gate_usable": old_gate_usable,
        "new_gate_usable": live_usable,
        "superseded_deleted_table_usable": before_usable,
        "superseded_deleted_table_label": (
            "BEFORE (superseded deleted size table): %d/%d usable when admission used the deleted "
            "table's stored residual (%s us -> %s us bar for the %d moved cells); kept labelled as "
            "the deleted table's output, NOT the live contract"
            % (before_usable, len(raw), moved_stored, moved_before_thr, len(moved))),
        "moved_cells": moved,
        "note": ("Fresh 24-spec set gives 0/24 under old gate (not the 4/24 in bead description, "
                 "which was 8zqr's earlier probe on a different spec set). Live contract gives 20/24; "
                 "the superseded deleted-table 24/24 stays labelled BEFORE, not silently replaced."),
        "ac1": "per-row decision table with all four gate inputs + deciding criterion: decision_table.json",
        "ac2_raw_per_trial_series": (
            "DECISION: raw per-trial series were NOT retained in the measurement artifact (only "
            "aggregates empty_p05_ms/empty_p95_ms/n_trials=20). The clock-boost hypothesis is supported "
            "by the aggregates (within_std_us inflated vs residual_us) and the family-aware threshold "
            "correction. Replacing criterion for the raw-series evidence: the gate decision is fully "
            "determined by (i) kernel_us >= threshold where threshold = 5*nearest_residual(size) for "
            "compute_bound families (5*max(within_std_us,nearest_residual(size)) otherwise) and (ii) "
            "not grid_capped (per-dimension actual grid). This live criterion reproduces the 20/24 "
            "recovery, the moved cells 0-3, and the AC3 re-derived verdicts in ac3_table.json, so the "
            "raw series are not needed for the gate decision."),
        "ac3_rerun": {
            "1jf_corpus": ("live re-derived 400/807 usable (superseded stored residual BEFORE 673, "
                           "273 flips) via gen_ac3.py -> ac3_table.json"),
            "8zqr_16kb_strided_read": ("38/38 still rejected (memory-bound, threshold unchanged) — "
                                       "verified by gen_ac3.py -> ac3_table.json"),
            "8zqr_powered": ("live re-derived 289/539 usable (superseded stored residual BEFORE 430, "
                             "141 flips) — verified by gen_ac3.py -> ac3_table.json"),
        },
        "ac4_8zqr_probe": "Annotated as superseded (gate artefact: 4->24); replaced by gpu-sim-u5r4 measured n.",
        "ac5_ledger_row": "tests/test_grid_capped_boundary.py::test_measure_build_row_uses_shared_symbol_under_monkeypatch",
        "ac5": "tests/test_grid_capped_boundary.py::test_measure_build_row_uses_shared_symbol_under_monkeypatch (rebound ledger row)",
    }
    return record


def dumps(record):
    return json.dumps(record, indent=2, sort_keys=False) + "\n"


def summary_text(rec):
    out = [
        "gpu-sim-4r9k: admission/thresholds re-derived under the LIVE contract (gpu-sim-fl42)",
        "contract: RESIDUAL_US = %s us via measure.nearest_residual(size); compute-bound bar = %s us"
        % (rec["contract"]["residual_us"], rec["contract"]["compute_bound_threshold_us"]),
        "measured_gemm.jsonl: %d specs; old pre-4r9k gate = %d/%d usable; LIVE usable = %d/%d; %s"
        % (rec["reproduction"]["n_specs"], rec["old_gate_usable"],
           rec["reproduction"]["n_specs"], rec["new_gate_usable"],
           rec["reproduction"]["n_specs"], rec["superseded_deleted_table_label"]),
        "stored column: %s" % rec["contract"]["stored_residual_column_status"],
        "moved cells (%d):" % len(rec["moved_cells"]),
    ]
    for m in rec["moved_cells"]:
        out.append(
            "  build_idx=%s %s size=%s block=%s grid=%s kernel_us=%s within_std_us=%s "
            "live_threshold_us=%s before_threshold_us=%s live_usable=%s before_usable=%s reason=%s"
            % (m["build_idx"], m["family"], m["size"], m["block"], m["grid"], m["kernel_us"],
               m["within_std_us"], m["threshold_live_us"],
               m["threshold_superseded_deleted_table_us"], m["live_usable"],
               m["superseded_usable"], m["live_rejection_reason"]))
    out += [
        "AC3 re-derived (old limb = labelled BEFORE; live limb = nearest_residual(size)):",
        "  1jf_corpus              " + rec["ac3_rerun"]["1jf_corpus"],
        "  8zqr_powered            " + rec["ac3_rerun"]["8zqr_powered"],
        "  8zqr_16kb_strided_read  " + rec["ac3_rerun"]["8zqr_16kb_strided_read"],
        "",
    ]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.write == a.check:
        ap.error("exactly one of --write / --check")
    record = build_record()
    fresh = dumps(record)
    transcript = summary_text(record)
    if a.write:
        METRICS.write_text(fresh)
        print(transcript, end="")
        return
    committed = METRICS.read_text() if METRICS.exists() else ""
    if committed != fresh:
        diff = list(difflib.unified_diff(committed.splitlines(), fresh.splitlines(),
                                         "committed/metrics.json", "derived/metrics.json", lineterm=""))
        print("\n".join(diff[:80]))
        raise SystemExit("metrics.json is NOT what these inputs derive (stale or hand-edited)")
    if OUTPUT.exists() and OUTPUT.read_text() != transcript:
        diff = list(difflib.unified_diff(OUTPUT.read_text().splitlines(), transcript.splitlines(),
                                         "committed/output.log", "derived/output.log", lineterm=""))
        print("\n".join(diff[:80]))
        raise SystemExit("output.log is NOT the transcript this record derives")
    print("4r9k metrics.json matches the inputs it claims to derive from")


if __name__ == "__main__":
    main()
