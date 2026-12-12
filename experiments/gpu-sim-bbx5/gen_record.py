#!/usr/bin/env python3
"""gpu-sim-bbx5: the successor record for bch9+elq2 on the fixed ring price.

xyy1 collapsed the ring-phase price to steps*(alpha+hop_s) in the C predictor,
the enforced window AND the Python mirror (epic_cluster/nccl_cost.py). bch9's
Pareto table and elq2's base_winner were priced THROUGH that mirror, so on the
fixed tree their committed numbers are no longer reproducible. The landed
records are append-only and are NOT rewritten: this generator re-runs both
generators on the current tree and writes a NEW record that

  * carries the corrected Pareto table and the elq2 cross-check,
  * carries a FIELD-BY-FIELD delta against both landed records (every moved
    leaf, counted; a moved field left out is a failure of the bead),
  * pins the landed records' bytes (sha256) so "append-only" is tested,
  * names the superseded pin and the decisions that changed.

Run:  python3 experiments/gpu-sim-bbx5/gen_record.py [out.json]
"""
import hashlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
BCH9 = ROOT / "experiments" / "gpu-sim-bch9" / "metrics.json"
ELQ2 = ROOT / "experiments" / "gpu-sim-elq2" / "metrics.json"
XYy1_LAND = "322a25cb"  # the collapse, landed on main (git log --grep xyy1)
MEASURED_MAIN = "1b4f1f80"  # the trunk this record was measured on. A FIXED
# declaration, never `git rev-parse HEAD`: the record must regenerate
# byte-identically on the branch, on main after landing, and in a clean clone
# (jg22's lesson -- a floating identity makes every check a false drift).


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def run_generator(script, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([sys.executable, str(script), str(out)],
                          cwd=str(ROOT), capture_output=True, text=True)
    return proc


def walk_delta(old, new, path="", out=None):
    """Every moved LEAF, as (path, old, new); structure changes named too."""
    if out is None:
        out = []
    if isinstance(old, dict) and isinstance(new, dict):
        for k in sorted(set(old) | set(new)):
            walk_delta(old.get(k), new.get(k), f"{path}.{k}" if path else k, out)
    elif isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            out.append({"path": f"{path}[len]", "old": len(old), "new": len(new)})
        for i in range(max(len(old), len(new))):
            walk_delta(old[i] if i < len(old) else None,
                       new[i] if i < len(new) else None,
                       f"{path}[{i}]", out)
    elif old != new:
        out.append({"path": path, "old": old, "new": new})
    return out


def row_index(metrics, row):
    """Stable column of a row: (model, convention, batch)."""
    return [r for r in metrics["rows"]
            if (r["model"], r["convention"], r["batch"])
            == (row["model"], row["convention"], row["batch"])]


def base_winner_flips(old, new):
    flips = []
    for row in new["rows"]:
        before = row_index(old, row)
        if before and before[0]["base_winner"] != row["base_winner"]:
            flips.append({
                "model": row["model"],
                "convention": row["convention"],
                "batch": row["batch"],
                "old": before[0]["base_winner"],
                "new": row["base_winner"],
            })
    return flips


def delta_block(old, new):
    moved = walk_delta(old, new)
    return {
        "n_moved": len(moved),
        "moved": moved,
        "base_winner_flips": base_winner_flips(old, new),
    }


def main(argv):
    out = pathlib.Path(argv[1]) if len(argv) > 1 else HERE / "metrics.json"
    scratch = ROOT / ".lab" / "tmp" / "bbx5"
    bch9_new = scratch / "bch9.metrics.json"
    elq2_new = scratch / "elq2.metrics.json"
    p1 = run_generator(ROOT / "experiments" / "gpu-sim-bch9" / "gen_metrics.py",
                       bch9_new)
    if p1.returncode != 0 and "mismatch" not in (p1.stdout + p1.stderr).lower():
        sys.stderr.write(p1.stdout + p1.stderr)
        raise SystemExit("bch9 generator failed (not only its elq2 cross-check)")
    p2 = run_generator(ROOT / "experiments" / "gpu-sim-elq2" / "gen_metrics.py",
                       elq2_new)
    if p2.returncode != 0:
        sys.stderr.write(p2.stdout + p2.stderr)
        raise SystemExit("elq2 generator failed")
    bch9_landed = json.loads(BCH9.read_text())
    elq2_landed = json.loads(ELQ2.read_text())
    bch9_fixed = json.loads(bch9_new.read_text())
    elq2_fixed = json.loads(elq2_new.read_text())

    # bch9's own elq2 cross-check: on the fixed tree it trips on the ONE
    # base_winner that flips (the bead's measured 0 -> 1).
    cross = bch9_fixed.get("elq2_cross_check") or {}
    record = {
        "bead": "gpu-sim-bbx5",
        "what": ("successor to bch9+elq2 on the collapsed ring price "
                 "(steps*(alpha+hop_s)): the landed tables were priced through "
                 "the retired Python mirror and are no longer reproducible"),
        "code": {
            "price": "steps * (alpha + hop_s) in both regimes",
            "xyy1_land": XYy1_LAND,
            "python_mirror": "epic_cluster/nccl_cost.py",
            "main": MEASURED_MAIN,
        },
        "regime": {
            "n_gpus": 800,
            "fabric": "100x8",
            "band": {"lo": 0.81103, "hi": 1.233, "n_log_spaced": 41,
                     "n_elq2": 5,
                     "n_total": bch9_fixed["grid"]["n_total"]},
            "elq2_factors": elq2_fixed["factors"],
        },
        "pareto": bch9_fixed,
        "elq2": elq2_fixed,
        "delta_vs_bch9": delta_block(bch9_landed, bch9_fixed),
        "delta_vs_elq2": delta_block(elq2_landed, elq2_fixed),
        "bch9_own_elq2_cross_check": {
            "n_mismatches": len(cross.get("mismatches") or []),
            "mismatches": cross.get("mismatches") or [],
        },
        "aggregate": {
            "worst_regret_pct_max": {
                "old": bch9_landed["aggregates"]["worst_regret_pct_max"],
                "new": bch9_fixed["aggregates"]["worst_regret_pct_max"],
            },
            "n_rows_flipping_5": bch9_fixed["aggregates"]["n_rows_flipping_5"],
            "n_rows_flipping_46": bch9_fixed["aggregates"]["n_rows_flipping_46"],
            "n_invariant": bch9_fixed["aggregates"]["n_invariant"],
        },
        "pins": {
            "experiments/gpu-sim-bch9/metrics.json": "sha256:" + sha256(BCH9),
            "experiments/gpu-sim-elq2/metrics.json": "sha256:" + sha256(ELQ2),
            "supersedes": ("experiments/gpu-sim-bch9/run.sh's reproducibility "
                           "pin, retired by name in xyy1's FINDING: bch9/elq2 "
                           "reproducibility is UNPINNED from xyy1's land until "
                           "this record lands. The replacement is this record's "
                           "verify.py, which asserts the CURRENT mirror's "
                           "numbers against it -- never a tolerance."),
        },
        "findings": {
            "decisions_changed": [
                f"{f['model']} / {f['convention']} / batch {f['batch']}: "
                f"base_winner {f['old']} -> {f['new']}"
                for f in base_winner_flips(bch9_landed, bch9_fixed)
            ],
            "aggregate_change": (
                "worst_regret_pct_max %s -> %s"
                % (bch9_landed["aggregates"]["worst_regret_pct_max"],
                   bch9_fixed["aggregates"]["worst_regret_pct_max"])),
            "elq2_cross_check": ("bch9's own cross-check goes 0 -> %d "
                                 "mismatch(es) on the fixed mirror: the landed "
                                 "elq2 winner on the affected row was priced by "
                                 "the retired price"
                                 % len(cross.get("mismatches") or [])),
        },
        "gate": "n/a (CPU-only analysis); run.sh is the check",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({
        "n_moved_vs_bch9": record["delta_vs_bch9"]["n_moved"],
        "n_moved_vs_elq2": record["delta_vs_elq2"]["n_moved"],
        "base_winner_flips": len(record["delta_vs_bch9"]["base_winner_flips"]),
        "aggregate": record["findings"]["aggregate_change"],
        "elq2_mismatches": record["bch9_own_elq2_cross_check"]["n_mismatches"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
