#!/usr/bin/env python3
"""gpu-sim-fl42: the record for 4r9k's re-derived admission (CPU-only, deterministic).

The defect (filed from gpu-sim-6ofy): experiments/gpu-sim-4r9k computed admission from a STORED
residual_us column (0.078, the deleted size table's value read as us) instead of re-deriving it
from kernel_us / within_std_us / size.  Under the live contract measure.nearest_residual(size)
(RESIDUAL_US = 1.184 us) the same 24 measured_gemm rows are 20 usable, not 24; cells 0-3 move.

What this generator does on every run:
  * re-derives every live threshold and admission from the committed raw columns
    (kernel_us, within_std_us, size, family, grid) via measure.nearest_residual(size) and
    grid_limits.grid_capped(grid), WITH a tolerance against the shared gate_decision();
  * requires measured_gemm.jsonl to carry no stored residual_us column and to label the old
    stored outputs *_provenance_only; live admission never reads them;
  * re-derives the AC3 counts from the committed 1jf / powered / 16kb rows (the old limb reads
    the legacy stored residual only as the labelled BEFORE comparison);
  * writes metrics.json (bytes are the record) and prints the transcript output.log derives from.

Run through run.sh: --measure writes metrics.json + output.log; --verify compares both.
"""
import argparse
import difflib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "gpu-sim-8zqr"))

import measure as M  # noqa: E402
from scripts.grid_limits import grid_capped  # noqa: E402

ART4 = ROOT / "experiments" / "gpu-sim-4r9k"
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


def _jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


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


def _gc(row):
    if "grid" in row:
        return bool(grid_capped(row["grid"]))
    return bool(row.get("grid_capped"))


def _derive_rows(rows):
    """Re-derive LIVE verdicts from kernel_us / within_std_us / size / grid."""
    out = []
    for r in rows:
        kernel_us = r.get("kernel_us_total", r["kernel_us"])
        within = r["within_std_us"]
        cb = r.get("family", "") in COMPUTE_BOUND
        residual = M.nearest_residual(r["size"])
        threshold = _threshold(within, residual, cb)
        gc = _gc(r)
        usable = (kernel_us >= threshold) and (not gc) and (kernel_us > 0)
        out.append({
            "kernel_us": kernel_us, "within_std_us": within, "residual_us": residual,
            "threshold_us": threshold, "grid_capped": gc, "usable": usable,
            "reason": _reason(kernel_us, threshold, gc),
        })
    return out


def _legacy_usable(rows):
    """BEFORE (superseded): the old gate reading the legacy stored residual column.

    On measured_gemm this is the deleted size table's provenance column (labelled BEFORE); on
    the external corpora it is their legacy stored residual_us (labelled BEFORE).  Never live.
    """
    out = []
    for r in rows:
        kernel_us = r.get("kernel_us_total", r["kernel_us"])
        within = r["within_std_us"]
        residual = r.get("residual_us", r.get("stored_residual_us_provenance_only"))
        assert residual is not None, r
        threshold = _threshold(within, residual, False)
        gc = _gc(r)
        out.append((kernel_us >= threshold) and (not gc) and (kernel_us > 0))
    return out


def build_record():
    raw = _jsonl(ART4 / "measured_gemm.jsonl")
    assert len(raw) == 24, len(raw)
    decision = json.loads((ART4 / "decision_table.json").read_text())
    ac3 = json.loads((ART4 / "ac3_table.json").read_text())

    # ---- 4r9k measured_gemm: live thresholds/admissions re-derived with tolerance ----
    derived = _derive_rows(raw)
    assert len(decision["rows"]) == len(raw)
    for i, (r, d, out) in enumerate(zip(raw, decision["rows"], derived)):
        # stored residual column must be DELETED or labelled provenance-only; live never reads it
        assert "residual_us" not in r, i
        for k in PROVENANCE_KEYS:
            assert k in r, (i, k)
        kernel_us = r["kernel_us"]
        assert abs(out["residual_us"] - d["live_residual_us"]) <= 1e-12, (i, d, out)
        assert abs(out["threshold_us"] - d["live_threshold_us"]) <= TOL_US, (i, d, out)
        assert out["grid_capped"] == d["live_grid_capped"], (i, d, out)
        assert out["usable"] == d["live_usable"] and out["usable"] == out["usable"], (i, d, out)
        assert out["reason"] == d["live_rejection_reason"], (i, d, out)
        # shared gate function agrees with the re-derivation within tolerance
        gu, gthr, ggc, greason = M.gate_decision(r)
        assert gu == out["usable"] and ggc == out["grid_capped"] and greason == out["reason"], i
        assert abs(gthr - out["threshold_us"]) <= TOL_US, (i, gthr, out["threshold_us"])
        # the provenance column is not an admission input: moving it must not move the verdict
        moved_prov = dict(r, stored_residual_us_provenance_only=999.0)
        assert M.gate_decision(moved_prov) == (gu, gthr, ggc, greason), i
        # BEFORE superseded deleted-table threshold from the labelled provenance column
        stored = r["stored_residual_us_provenance_only"]
        before_thr = _threshold(r["within_std_us"], stored, r["family"] in COMPUTE_BOUND)
        assert abs(before_thr - d["superseded_deleted_table_threshold_us"]) <= TOL_US, i
        before_usable = (kernel_us >= before_thr) and (not out["grid_capped"]) and (kernel_us > 0)
        assert before_usable == d["superseded_deleted_table_usable"], i

    live_usable = sum(1 for o in derived if o["usable"])
    before_usable = sum(1 for d in decision["rows"] if d["superseded_deleted_table_usable"])
    old_gate_usable = sum(1 for r in raw if bool(r["stored_target_usable_provenance_only"]))
    assert live_usable == 20 and before_usable == 24 and old_gate_usable == 0

    moved = []
    for i, (r, d, out) in enumerate(zip(raw, decision["rows"], derived)):
        if d["superseded_deleted_table_usable"] != out["usable"]:
            assert d["moved"], i
            moved.append({
                "build_idx": r["build_idx"],
                "family": r["family"],
                "size": r["size"],
                "block": r["block"],
                "grid": r["grid"],
                "kernel_us": r["kernel_us"],
                "within_std_us": r["within_std_us"],
                "stored_residual_us_provenance_only": r["stored_residual_us_provenance_only"],
                "threshold_superseded_deleted_table_us": d["superseded_deleted_table_threshold_us"],
                "threshold_live_us": out["threshold_us"],
                "live_residual_us": out["residual_us"],
                "superseded_usable": d["superseded_deleted_table_usable"],
                "live_usable": out["usable"],
                "live_rejection_reason": out["reason"],
                "why": ("kernel_us %s us is below the live threshold LAUNCH_FACTOR*nearest_residual(size)"
                        " = %s us; the superseded deleted size table's stored residual %s us gave a %s us"
                        " bar, which this row cleared"
                        % (r["kernel_us"], out["threshold_us"],
                           r["stored_residual_us_provenance_only"],
                           d["superseded_deleted_table_threshold_us"])),
            })
    assert [m["build_idx"] for m in moved] == [0, 1, 2, 3], moved
    assert all(m["live_rejection_reason"] == "below_threshold" for m in moved)
    assert [m["build_idx"] for m in decision["moved_cells"]] == [0, 1, 2, 3]

    # ---- AC3: re-derive counts from the committed corpora rows ----
    stagec = _jsonl(ROOT / "experiments/gpu-sim-8zqr/measured_stageC.jsonl")
    kb16 = [r for r in stagec if r.get("size") == 16384]
    kb16_old = _legacy_usable(kb16)
    kb16_live = _derive_rows(kb16)
    kb16_block = {
        "total": len(kb16),
        "old_rejected": sum(1 for u in kb16_old if not u),
        "new_rejected": sum(1 for d in kb16_live if not d["usable"]),
        "unchanged_rejected": (all(not u for u in kb16_old)
                               and all(not d["usable"] for d in kb16_live)),
    }
    assert kb16_block == ac3["8zqr_16kb_strided_read"], (kb16_block, ac3)

    powered = _jsonl(ROOT / "experiments/gpu-sim-8zqr/powered_rows.jsonl")
    po_old = _legacy_usable(powered)
    po_live = _derive_rows(powered)
    powered_block = {
        "total": len(powered),
        "usable_old": sum(1 for u in po_old if u),
        "usable_new": sum(1 for d in po_live if d["usable"]),
        "flips": sum(1 for a, d in zip(po_old, po_live) if a != d["usable"]),
    }
    assert powered_block == ac3["8zqr_powered"], (powered_block, ac3)

    jf = json.loads((ROOT / "experiments/gpu-sim-1jf/metrics.json").read_text())["rows"]
    jf_old = _legacy_usable(jf)
    jf_live = _derive_rows(jf)
    jf_block = {
        "total": len(jf),
        "usable_old": sum(1 for u in jf_old if u),
        "usable_new": sum(1 for d in jf_live if d["usable"]),
        "flips": sum(1 for a, d in zip(jf_old, jf_live) if a != d["usable"]),
    }
    assert jf_block == ac3["1jf_corpus"], (jf_block, ac3)
    assert jf_block["usable_new"] == 400 and jf_block["usable_old"] == 673 and jf_block["flips"] == 273

    moved_stored = sorted({m["stored_residual_us_provenance_only"] for m in moved})
    moved_before_thr = sorted({m["threshold_superseded_deleted_table_us"] for m in moved})
    stored_desc = ", ".join("%g" % v for v in moved_stored)
    before_thr_desc = ", ".join("%g" % v for v in moved_before_thr)
    record = {
        "bead": "gpu-sim-fl42",
        "gate": ("none -- CPU-only re-derivation; no gate run is claimed by this record "
                 "(the pre-submit gate is requested separately)"),
        "what": ("4r9k admission/thresholds re-derived from kernel_us / within_std_us / size; the "
                 "stored residual_us column is provenance-only, and the superseded %d/%d is labelled "
                 "as the deleted size table's BEFORE output" % (before_usable, len(raw))),
        "live_contract": {
            "residual_us": M.RESIDUAL_US,
            "residual_source": ("experiments/gpu-sim-8zqr/measure.py:nearest_residual(size) "
                                "(RESIDUAL_US = %.3f us)" % M.RESIDUAL_US),
            "launch_factor": M.LAUNCH_FACTOR,
            "compute_bound_families": list(COMPUTE_BOUND),
            "compute_bound_threshold_us": M.LAUNCH_FACTOR * M.RESIDUAL_US,
            "rule": ("compute-bound families: threshold = LAUNCH_FACTOR * nearest_residual(size); "
                     "otherwise threshold = LAUNCH_FACTOR * max(within_std_us, nearest_residual(size)); "
                     "usable iff kernel_us > 0 and kernel_us >= threshold and not grid_capped(grid)"),
            "tolerance_us": TOL_US,
            "stored_residual_column_status": (
                "stored residual_us DELETED from measured_gemm.jsonl and replaced by "
                + ", ".join(PROVENANCE_KEYS) + " (provenance only; never read by live admission)"),
            "dead_import": ("removed the dead import: experiments/gpu-sim-4r9k/gen_ac3.py now calls "
                            "nearest_residual(row['size']) in new_usable; its old arm reads the legacy "
                            "stored residual only for the labelled BEFORE comparison"),
        },
        "measured_gemm": {
            "input": "experiments/gpu-sim-4r9k/measured_gemm.jsonl",
            "n_specs": len(raw),
            "live_usable": live_usable,
            "live_ratio": "%d/%d" % (live_usable, len(raw)),
            "superseded_deleted_table_usable": before_usable,
            "superseded_deleted_table_ratio": "%d/%d" % (before_usable, len(raw)),
            "superseded_deleted_table_label": (
                "BEFORE (superseded deleted size table): %d/%d usable when admission used the deleted "
                "table's stored residual (%s us -> %s us bar for the %d moved cells); kept labelled "
                "as the deleted table's output, NOT the live contract"
                % (before_usable, len(raw), stored_desc, before_thr_desc, len(moved))),
            "old_gate_usable": old_gate_usable,
            "old_gate_label": ("old pre-4r9k gate output (stored threshold_us/target_usable "
                              "provenance): %d/%d" % (old_gate_usable, len(raw))),
            "moved_count": len(moved),
            "moved_cells": moved,
            "thresholds_rederived_with_tolerance_us": TOL_US,
            "decision_table": "experiments/gpu-sim-4r9k/decision_table.json",
        },
        "ac3_rederivation": {
            "method": ("re-derived from the committed rows by this generator; old limb reads the legacy "
                       "stored residual only as the labelled BEFORE comparison; live limb calls "
                       "nearest_residual(size)"),
            "table": "experiments/gpu-sim-4r9k/ac3_table.json",
            **ac3,
        },
        "reproduce": {
            "measure": "bash experiments/gpu-sim-fl42/run.sh --measure",
            "verify": "bash experiments/gpu-sim-fl42/run.sh --verify",
        },
    }
    return record


def dumps(record):
    return json.dumps(record, indent=2, sort_keys=True) + "\n"


def summary_text(record):
    """The transcript output.log carries, generated from the record alone."""
    lc = record["live_contract"]
    mg = record["measured_gemm"]
    ac3 = record["ac3_rederivation"]
    out = [
        "gpu-sim-fl42: 4r9k admission/thresholds re-derived from kernel_us / within_std_us / size",
        "",
        "live contract : nearest_residual(size) = RESIDUAL_US = %s us; LAUNCH_FACTOR = %s; "
        "compute-bound bar = %s us" % (lc["residual_us"], lc["launch_factor"],
                                       lc["compute_bound_threshold_us"]),
        "stored column : %s" % lc["stored_residual_column_status"],
        "dead import   : %s" % lc["dead_import"],
        "",
        "4r9k measured_gemm.jsonl (%d specs):" % mg["n_specs"],
        "  LIVE usable = %s; %s" % (mg["live_ratio"], mg["superseded_deleted_table_label"]),
        "  %s" % mg["old_gate_label"],
        "  moved cells (%d):" % mg["moved_count"],
    ]
    for m in mg["moved_cells"]:
        out.append(
            "    build_idx=%s %s size=%s block=%s grid=%s kernel_us=%s within_std_us=%s "
            "live_threshold_us=%s before_threshold_us=%s live_usable=%s before_usable=%s reason=%s"
            % (m["build_idx"], m["family"], m["size"], m["block"], m["grid"], m["kernel_us"],
               m["within_std_us"], m["threshold_live_us"],
               m["threshold_superseded_deleted_table_us"], m["live_usable"],
               m["superseded_usable"], m["live_rejection_reason"]))
    out += [
        "",
        "AC3 re-derived from the committed rows (old limb = labelled BEFORE):",
        "  1jf_corpus              rows=%s old_usable=%s live_usable=%s flips=%s"
        % (ac3["1jf_corpus"]["total"], ac3["1jf_corpus"]["usable_old"],
           ac3["1jf_corpus"]["usable_new"], ac3["1jf_corpus"]["flips"]),
        "  8zqr_powered            rows=%s old_usable=%s live_usable=%s flips=%s"
        % (ac3["8zqr_powered"]["total"], ac3["8zqr_powered"]["usable_old"],
           ac3["8zqr_powered"]["usable_new"], ac3["8zqr_powered"]["flips"]),
        "  8zqr_16kb_strided_read  rows=%s old_rejected=%s new_rejected=%s unchanged=%s"
        % (ac3["8zqr_16kb_strided_read"]["total"],
           ac3["8zqr_16kb_strided_read"]["old_rejected"],
           ac3["8zqr_16kb_strided_read"]["new_rejected"],
           ac3["8zqr_16kb_strided_read"]["unchanged_rejected"]),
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
    committed_out = OUTPUT.read_text() if OUTPUT.exists() else ""
    if committed_out != transcript:
        diff = list(difflib.unified_diff(committed_out.splitlines(), transcript.splitlines(),
                                         "committed/output.log", "derived/output.log", lineterm=""))
        print("\n".join(diff[:80]))
        raise SystemExit("output.log is NOT the transcript this record derives")
    print("metrics.json matches the inputs it claims to derive from; output.log matches its transcript")


if __name__ == "__main__":
    main()
