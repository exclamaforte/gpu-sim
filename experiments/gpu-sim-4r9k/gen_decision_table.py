#!/usr/bin/env python3
"""gpu-sim-fl42: re-derive 4r9k admission/thresholds from inputs; stored residual is provenance only.

Runs on CPU.  Every live threshold and admission in decision_table.json is derived from the
committed measured inputs (kernel_us / within_std_us / size, plus the actual grid for the
grid-capped check) through the live measure contract `nearest_residual(size)` (RESIDUAL_US =
1.184 us).  It never reads a stored residual column for live admission.  The superseded BEFORE
number (24/24 usable under the deleted size table's stored residual, e.g. 0.078 us) is kept
labelled as the deleted table's output for comparison, per the 6ofy BEFORE-row pattern.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "gpu-sim-8zqr"))
sys.path.insert(0, str(REPO))

from measure import LAUNCH_FACTOR, RESIDUAL_US, nearest_residual  # noqa: E402
from scripts.grid_limits import grid_capped  # noqa: E402

MEASURED = HERE / "measured_gemm.jsonl"
COMMITTED = HERE / "decision_table.json"
SCRATCH = REPO / ".lab" / "tmp" / "decision_table.recomputed.json"
COMPUTE_BOUND_FAMILIES = ("gemm_naive", "matmul")


def rejection_reason(kernel_us, threshold, gc):
    if kernel_us >= threshold and (not gc) and kernel_us > 0:
        return "accepted"
    if kernel_us <= 0:
        return "non_positive_kernel"
    if gc:
        return "grid_capped"
    if kernel_us < threshold:
        return "below_threshold"
    return "unknown"


def _threshold(within, residual, compute_bound):
    if compute_bound and residual > 0:
        return LAUNCH_FACTOR * residual
    return LAUNCH_FACTOR * max(within, residual) if (within > 0 or residual > 0) else 0.0


def build():
    rows = []
    for line in MEASURED.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        kernel_us = d.get("kernel_us_total", d["kernel_us"])
        within = d["within_std_us"]
        family = d["family"]
        compute_bound = family in COMPUTE_BOUND_FAMILIES
        # LIVE contract: derive the residual from the input size via measure.nearest_residual.
        live_residual = nearest_residual(d["size"])
        live_threshold = _threshold(within, live_residual, compute_bound)
        live_gc = bool(grid_capped(d["grid"]))
        live_usable = (kernel_us >= live_threshold) and (not live_gc) and (kernel_us > 0)
        live_reason = rejection_reason(kernel_us, live_threshold, live_gc)

        # BEFORE (superseded): the deleted size table's stored residual, now labelled
        # provenance-only in measured_gemm.jsonl; kept only to show what moved and why.
        stored_residual = d["stored_residual_us_provenance_only"]
        superseded_threshold = _threshold(within, stored_residual, compute_bound)
        superseded_usable = (kernel_us >= superseded_threshold) and (not live_gc) and (kernel_us > 0)
        superseded_reason = rejection_reason(kernel_us, superseded_threshold, live_gc)

        rows.append({
            "build_idx": d["build_idx"],
            "family": family,
            "size": d["size"],
            "block": d["block"],
            "grid": d["grid"],
            "kernel_us": kernel_us,
            "within_std_us": within,
            "live_residual_us": live_residual,
            "live_threshold_us": live_threshold,
            "live_grid_capped": live_gc,
            "live_usable": live_usable,
            "live_rejection_reason": live_reason,
            "superseded_deleted_table_residual_us_provenance_only": stored_residual,
            "superseded_deleted_table_threshold_us": superseded_threshold,
            "superseded_deleted_table_usable": superseded_usable,
            "superseded_deleted_table_rejection_reason": superseded_reason,
            "moved": superseded_usable != live_usable,
        })

    moved_cells = [
        {
            "build_idx": r["build_idx"],
            "family": r["family"],
            "size": r["size"],
            "block": r["block"],
            "grid": r["grid"],
            "kernel_us": r["kernel_us"],
            "within_std_us": r["within_std_us"],
            "threshold_superseded_deleted_table_us": r["superseded_deleted_table_threshold_us"],
            "threshold_live_us": r["live_threshold_us"],
            "superseded_usable": r["superseded_deleted_table_usable"],
            "live_usable": r["live_usable"],
            "live_rejection_reason": r["live_rejection_reason"],
            "why": ("kernel_us %.4g us is below the live threshold 5*nearest_residual(size) = %.4g us; "
                    "the deleted size table's stored residual yielded a %.4g us bar"
                    % (r["kernel_us"], r["live_threshold_us"],
                       r["superseded_deleted_table_threshold_us"])),
        }
        for r in rows if r["moved"]
    ]
    superseded_usable = sum(1 for r in rows if r["superseded_deleted_table_usable"])
    live_usable = sum(1 for r in rows if r["live_usable"])
    raw = [json.loads(l) for l in MEASURED.read_text().splitlines() if l.strip()]
    old_gate_usable = sum(1 for d in raw if d["stored_target_usable_provenance_only"])
    table = {
        "n_specs": len(rows),
        "contract": {
            "residual_us": RESIDUAL_US,
            "residual_source": "experiments/gpu-sim-8zqr/measure.py:nearest_residual(size) (RESIDUAL_US)",
            "launch_factor": LAUNCH_FACTOR,
            "compute_bound_families": list(COMPUTE_BOUND_FAMILIES),
            "rule": ("compute-bound families: threshold = LAUNCH_FACTOR * nearest_residual(size); "
                     "otherwise threshold = LAUNCH_FACTOR * max(within_std_us, nearest_residual(size)); "
                     "usable iff kernel_us > 0 and kernel_us >= threshold and not grid_capped(grid)"),
            "stored_columns": ("measured_gemm.jsonl's stored_residual_us_provenance_only, "
                               "stored_threshold_us_provenance_only, stored_grid_capped_provenance_only "
                               "and stored_target_usable_provenance_only are superseded outputs of the "
                               "deleted size table / old gate; provenance only, NEVER admission inputs"),
        },
        "old_gate_usable": old_gate_usable,
        "old_gate_label": ("old pre-4r9k gate output (stored threshold_us/target_usable provenance): "
                           "%d/%d usable" % (old_gate_usable, len(rows))),
        "superseded_deleted_table_usable": superseded_usable,
        "superseded_deleted_table_label": (
            "BEFORE (superseded deleted size table): %d/%d usable when admission used the "
            "stored deleted-table residual (stored_residual_us_provenance_only); kept labelled "
            "as the deleted table's output, NOT the live contract" % (superseded_usable, len(rows))),
        "live_usable": live_usable,
        "moved_cells": moved_cells,
        "rows": rows,
    }
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write decision_table.json from the tree instead of checking it")
    args = ap.parse_args()
    table = build()
    SCRATCH.parent.mkdir(parents=True, exist_ok=True)
    fresh = json.dumps(table, indent=2) + "\n"
    SCRATCH.write_text(fresh)
    if args.write:
        COMMITTED.write_text(fresh)
        print("wrote %s" % COMMITTED)
        return
    committed = json.loads(COMMITTED.read_text())
    if table != committed:
        def find_diff(a, b, path=""):
            if type(a) != type(b):
                return path or "<root>", a, b
            if isinstance(a, dict):
                for k in a:
                    if k not in b:
                        return f"{path}/{k}", a.get(k), None
                    r = find_diff(a[k], b[k], f"{path}/{k}")
                    if r:
                        return r
                for k in b:
                    if k not in a:
                        return f"{path}/{k}", None, b.get(k)
            elif isinstance(a, list):
                if len(a) != len(b):
                    return f"{path}[len]", len(a), len(b)
                for i, (x, y) in enumerate(zip(a, b)):
                    r = find_diff(x, y, f"{path}[{i}]")
                    if r:
                        return r
            else:
                if a != b:
                    return path or "<root>", a, b
            return None
        r = find_diff(table, committed)
        if r:
            path, av, bv = r
            print(f"MISMATCH at {path}: recomputed={av!r} committed={bv!r}")
            sys.exit(1)
    print("OK: decision table recomputes identically (%d rows, live %d usable; "
          "superseded deleted-table %d usable; %d moved)"
          % (table["n_specs"], table["live_usable"],
             table["superseded_deleted_table_usable"], len(table["moved_cells"])))


if __name__ == "__main__":
    main()
