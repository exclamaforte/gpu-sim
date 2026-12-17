#!/usr/bin/env python3
"""gpu-sim-fl42: AC3 rerun comparisons re-derived from committed rows under the LIVE contract.

BEFORE (`old_usable`) is the old gate with the legacy stored residual column (provenance only:
the superseded deleted size table).  AFTER (`new_usable`) re-derives the residual from the row's
size through the live contract, measure.nearest_residual(size) (RESIDUAL_US = 1.184 us), and
computes the family-aware threshold from kernel_us / within_std_us / size.  No live threshold
or admission reads a stored residual_us column.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "gpu-sim-8zqr"))
from scripts.grid_limits import grid_capped  # noqa: E402
from measure import LAUNCH_FACTOR, nearest_residual  # noqa: E402

STAGEC = REPO / "experiments" / "gpu-sim-8zqr" / "measured_stageC.jsonl"
POWERED = REPO / "experiments" / "gpu-sim-8zqr" / "powered_rows.jsonl"
JF = REPO / "experiments" / "gpu-sim-1jf" / "metrics.json"
COMMITTED = HERE / "ac3_table.json"
SCRATCH = REPO / ".lab" / "tmp" / "ac3_table.recomputed.json"
COMPUTE_BOUND_FAMILIES = ("gemm_naive", "matmul")


def _gc(row):
    if "grid" in row:
        return bool(grid_capped(row["grid"]))
    return bool(row.get("grid_capped"))


def _threshold(within, residual, compute_bound):
    if compute_bound and residual > 0:
        return LAUNCH_FACTOR * residual
    return LAUNCH_FACTOR * max(within, residual) if (within > 0 or residual > 0) else 0.0


def old_usable(row):
    """BEFORE (superseded): old gate using the row's stored legacy residual (provenance only)."""
    kernel_us = row.get("kernel_us_total", row["kernel_us"])
    within = row["within_std_us"]
    residual = row["residual_us"]  # legacy stored column on these committed records; BEFORE only
    threshold = _threshold(within, residual, False)
    return (kernel_us >= threshold) and (not _gc(row)) and (kernel_us > 0)


def new_usable(row, family):
    """AFTER (live contract): residual re-derived from size via measure.nearest_residual(size)."""
    kernel_us = row.get("kernel_us_total", row["kernel_us"])
    within = row["within_std_us"]
    residual = nearest_residual(row["size"])
    threshold = _threshold(within, residual, family in COMPUTE_BOUND_FAMILIES)
    return (kernel_us >= threshold) and (not _gc(row)) and (kernel_us > 0)


def _count_flips(rows):
    old = sum(1 for r in rows if old_usable(r))
    new = sum(1 for r in rows if new_usable(r, r.get("family", "")))
    flips = sum(1 for r in rows
                if old_usable(r) != new_usable(r, r.get("family", "")))
    return old, new, flips


def build():
    # 8zqr 16kb strided_read: rows with size==16384 in measured_stageC
    stagec = [json.loads(l) for l in STAGEC.read_text().splitlines() if l.strip()]
    kb16 = [r for r in stagec if r.get("size") == 16384]
    kb16_old_rejected = sum(1 for r in kb16 if not old_usable(r))
    kb16_new_rejected = sum(1 for r in kb16 if not new_usable(r, r.get("family", "")))
    kb16_total = len(kb16)

    # 8zqr powered: usable count under old stored residual vs live contract
    powered = [json.loads(l) for l in POWERED.read_text().splitlines() if l.strip()]
    powered_old, powered_new, powered_flips = _count_flips(powered)
    powered_total = len(powered)

    # 1jf corpus: 807 rows in experiments/gpu-sim-1jf/metrics.json
    jf_rows = json.loads(JF.read_text())["rows"]
    jf_old, jf_new, jf_flips = _count_flips(jf_rows)
    jf_total = len(jf_rows)

    table = {
        "8zqr_16kb_strided_read": {
            "total": kb16_total,
            "old_rejected": kb16_old_rejected,
            "new_rejected": kb16_new_rejected,
            "unchanged_rejected": (kb16_old_rejected == kb16_new_rejected and kb16_old_rejected == kb16_total),
        },
        "8zqr_powered": {
            "total": powered_total,
            "usable_old": powered_old,
            "usable_new": powered_new,
            "flips": powered_flips,
        },
        "1jf_corpus": {
            "total": jf_total,
            "usable_old": jf_old,
            "usable_new": jf_new,
            "flips": jf_flips,
        },
    }
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write ac3_table.json from the tree instead of checking it")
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
        # find first diff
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
    print("OK: AC3 table recomputes identically "
          "(1jf live %d/%d vs old %d; powered live %d/%d vs old %d; 16kb %d/%d rejected)"
          % (table["1jf_corpus"]["usable_new"], table["1jf_corpus"]["total"],
             table["1jf_corpus"]["usable_old"],
             table["8zqr_powered"]["usable_new"], table["8zqr_powered"]["total"],
             table["8zqr_powered"]["usable_old"],
             table["8zqr_16kb_strided_read"]["new_rejected"],
             table["8zqr_16kb_strided_read"]["total"]))


if __name__ == "__main__":
    main()
