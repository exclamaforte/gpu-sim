#!/usr/bin/env python3
"""Power / effective-n audit of u5r4's divergent_branch arm (gpu-sim-qaiu).

WHAT THIS FOUND, and why the original design was wrong:

The plan was "3 replicates per (size, block) cell to shrink the MDE". While
building it I checked what a cell actually IS in this arm and found that the
56 measured rows are **5 distinct configurations repeated 11-12 times each**:
the generated specs share one kernel source, block=256, and only five
(grid, n) pairs, so build_idx 0..55 is 5 configurations x ~11 copies. The
landed analysis treats those 56 rows as independent (n_usable=43), which
understates the CI by roughly sqrt(8.6) ~= 2.9x. The arm's effective sample
size is 5 configurations, not 56 rows.

Therefore MORE REPLICATES CANNOT ADD POWER: 3 x 56 rows is still 5
configurations. What this script does instead is state the arm honestly:

  * group by configuration signature (n, grid, block, block count);
  * median-combine ALL measurements of a configuration (11-12 repeats x 3
    replicates = 33 draws) -- this is the best estimate that configuration
    supports, and it also yields a direct measurement-noise figure;
  * report the paired GBT-vs-floor delta with a CI bootstrapped over
    CONFIGURATIONS (n=5), which is the true unit of independence;
  * report the as-landed row-level numbers side by side, so the size of the
    overstatement is visible rather than asserted;
  * report within-configuration log spread so a reader can see that the
    row-to-row variation in this arm is mostly repeat noise, not signal.

Models and features are u5r4's own (imported from its analyze.py), so the
GBT/floor comparison is unchanged: only the sample size is corrected.

Usage: python3 analyze_power.py [--out metrics.json]
"""
import argparse
import contextlib
import importlib.util
import io
import json
import math
import os
import sys
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARMS = REPO / "experiments" / "gpu-sim-u5r4"
REPLICATES = [HERE / f"measured_power_r{i}.jsonl" for i in (1, 2, 3)]
V1 = ARMS / "measured_rows_sizescale.jsonl"        # prior arm, 1 replicate
GEMM_V2 = ARMS / "measured_rows_v2.jsonl"          # contrast: a healthy arm
HOLDGRID = ARMS / "measured_rows_holdgrid.jsonl"   # same defect, other arm

# The gate citation is part of the RECORD this script generates (gpu-sim-dliz):
# check_gate_citations.py requires a 'gate' string on every metrics.json, and
# tests/test_qaiu.py compares this script's output byte-for-byte with the
# committed record, so the citation must be emitted here rather than
# hand-added to metrics.json. It is a declared-none form: qaiu has no passing
# gate yet, and the checker accepts the honest declaration.
GATE_CITATION = ("none -- no gate run is cited for this record; the pre-submit gate "
                 "was requested for this branch and its outcome was timeout/deferred "
                 "(attempts b41abb2c, 555ced6f), cited on the bead, not here")


def _load_u5r4():
    # u5r4/analyze.py writes its metrics at import time and refuses to run
    # without an explicit path. Point it at scratch: this analysis must never
    # write into the landed arm's artifact directory.
    os.environ.setdefault("U5R4_OUT", str(REPO / ".lab" / "tmp" / "qaiu-u5r4-import.json"))
    spec = importlib.util.spec_from_file_location("u5r4_analyze", ARMS / "analyze.py")
    mod = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _t(value):
    return tuple(value) if isinstance(value, (list, tuple)) else (value,)


def config_sig(row):
    """The unit of independence: one kernel, one problem size, one launch shape."""
    return (row["family"], row["size"], _t(row["grid"]), _t(row["block"]))


def repeat_census(rows):
    counts = {}
    for row in rows:
        counts[config_sig(row)] = counts.get(config_sig(row), 0) + 1
    repeats = sorted(counts.values(), reverse=True)
    return {"rows": len(rows), "distinct_configs": len(counts),
            "max_repeats_of_one_config": repeats[0] if repeats else 0,
            "median_repeats": statistics.median(repeats) if repeats else 0}


def group_configs(mod, rows):
    """Group rows into configurations; return per-config summary + usable flag."""
    groups = {}
    for row in rows:
        groups.setdefault(config_sig(row), []).append(row)
    configs = []
    for sig, rs in sorted(groups.items()):
        for r in rs:
            r["_usable"] = bool(mod.new_usable(r))
        # A configuration is usable iff a SUPERMAJORITY (>= 2/3) of its repeats
        # passed the per-row gate: the gate is a noise threshold, so one bad draw
        # in 33 must not discard a configuration, but a config that fails more
        # than a third of its repeats does not measure the same quantity.
        # Materiality: 16M is 33/33 (every repeat passes), so under EITHER an
        # 'every' rule or the supermajority rule exactly ONE configuration is
        # usable and the answer stays INSUFFICIENT. The usable window starts at
        # 16M on BOTH corpora; inside that window the model beats the floor; the
        # in-range GBT loss exists only in the row-level analysis of a single
        # configuration (16M).
        pos = [r["kernel_us"] for r in rs if r["_usable"] and r["kernel_us"] > 0]
        usable = len(pos) >= max(3, math.ceil(2 * len(rs) / 3))
        ys = [math.log10(v) for v in pos] or [float("nan")]
        base = dict(rs[0])
        base["y"] = statistics.median(ys)
        base["y_repeats"] = len(rs)
        base["y_repeats_usable"] = len(pos)
        base["pass_fraction"] = len(pos) / len(rs)
        base["y_spread_log"] = (max(ys) - min(ys)) if len(ys) > 1 else 0.0
        base["y_stdev_log"] = statistics.pstdev(ys) if len(ys) > 1 else 0.0
        base["_config_usable"] = usable
        configs.append(base)
    return configs


def stats(mod, cells):
    """Paired GBT-vs-floor stats with the CI bootstrapped over the given units."""
    if len(cells) < 3:
        return {"n_units": len(cells), "label": "INSUFFICIENT"}
    gbt_maes = []
    for seed in mod.SEEDS:
        g, _ = mod.train_gbt(seed)
        mae_g, _, _ = mod.eval_model(g, cells, mod.probe_phys_vec)
        gbt_maes.append(mae_g)
    mae_f, _, _ = mod.eval_model(mod.ridge, cells, mod.probe_phys_vec, is_ridge=True)
    g0, _ = mod.train_gbt(0)
    mae_g0, preds_g, ytrue = mod.eval_model(g0, cells, mod.probe_phys_vec)
    _, preds_f, _ = mod.eval_model(mod.ridge, cells, mod.probe_phys_vec, is_ridge=True)
    lo, hi, mean = mod.bootstrap_paired(preds_g, preds_f, ytrue, 1000, 0)
    mde = mod.mde_at_n(preds_g, preds_f, ytrue)
    gbt_mae = float(sum(gbt_maes) / len(gbt_maes))
    if hi < 0:
        label = "GBT_BETTER"
    elif lo > mod.DELTA:
        label = "FLOOR_BETTER"
    elif hi <= mod.DELTA:
        label = "TIE"
    elif mde > abs(mean):
        label = "NULL_BOUNDED"
    else:
        label = "UNRESOLVED"
    return {
        "n_units": len(cells),
        "gbt_mae": gbt_mae,
        "floor_mae": float(mae_f),
        "gbt_mae_seed0": mae_g0,
        "paired_delta_mean": mean,
        "paired_delta_ci": [lo, hi],
        "mde_log": mde,
        "mde_exceeds_effect": bool(mde > abs(mean)),
        "label": label,
    }


def _foreign_gpu_job():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL)
        return bool(out.strip())
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "metrics.json"))
    args = ap.parse_args()
    mod = _load_u5r4()

    reps = [load_jsonl(p) for p in REPLICATES]
    # Cross-replicate key-set equality: every replicate must carry the same
    # set of (family, build_idx) keys; a mismatch (dropped/added row) must
    # exit non-zero rather than silently averaging fewer rows.
    key_sets = [set((r["family"], r["build_idx"]) for r in rep) for rep in reps]
    if len(set(frozenset(ks) for ks in key_sets)) != 1:
        # report dropped/added keys by name
        base = key_sets[0]
        for i, ks in enumerate(key_sets[1:], 2):
            dropped = sorted(base - ks)
            added = sorted(ks - base)
            if dropped:
                print(f"REFUSE: replicate r{i} dropped keys: {dropped}", file=sys.stderr)
            if added:
                print(f"REFUSE: replicate r{i} added keys: {added}", file=sys.stderr)
        raise SystemExit(1)
    pooled = [r for rep in reps for r in rep]
    v1_rows = load_jsonl(V1)

    # 1. census: what is a row, what is a config
    census = {f"replicate_r{i+1}": repeat_census(rep) for i, rep in enumerate(reps)}
    census["pooled_3_replicates"] = repeat_census(pooled)
    census["v1_prior_arm"] = repeat_census(v1_rows)
    census["gemm_naive_v2_contrast"] = repeat_census(load_jsonl(GEMM_V2))
    census["divergent_holdgrid_contrast"] = repeat_census(load_jsonl(HOLDGRID))

    # 2. configuration-level summary (median over all pooled repeats)
    configs = group_configs(mod, pooled)
    usable = [c for c in configs if c["_config_usable"]]
    per_config = [{
        "n": c["size"],
        "grid": list(_t(c["grid"])),
        "block": list(_t(c["block"])),
        "repeats": c["y_repeats"],
        "repeats_usable": c["y_repeats_usable"],
        "pass_fraction": round(c["pass_fraction"], 3),
        "median_us": round(10 ** c["y"], 4),
        "spread_log10": round(c["y_spread_log"], 4),
        "stdev_log10": round(c["y_stdev_log"], 4),
        "config_usable": c["_config_usable"],
        "rejection_reason": c.get("rejection_reason"),
    } for c in configs]

    # 3. the honest comparison: paired delta bootstrapped over configs
    corrected = stats(mod, usable)

    # 4. what the landed arm reported: rows treated as independent
    v1_usable_rows = [r for r in v1_rows if mod.new_usable(r)]
    as_landed = stats(mod, v1_usable_rows)

    spreads = sorted(c["y_stdev_log"] for c in configs)
    result = {
        "bead": "gpu-sim-qaiu",
        "question": "Does divergent_branch's in-range GBT loss survive more measurement?",
        "finding": ("The 56-row arm contains 5 distinct configurations repeated 11-12x. "
                    "More replicates cannot add power; n_eff is 5, not 43/56. "
                    "The landed CI is understated by roughly sqrt(rows/configs) ~= 2.9x."),
        "row_vs_config_census": census,
        "configs": per_config,
        "corrected_over_configs": corrected,
        "as_landed_over_rows": as_landed,
        "label_triple": {
            "u5r4_committed_rule": "UNRESOLVED" if as_landed["label"] in ("NULL_BOUNDED", "UNRESOLVED") else as_landed["label"],
            "qaiu_as_landed_rule": as_landed["label"],
            "corrected_unit": corrected["label"],
        },
        "label_rule": ("u5r4/analyze.py:238-247 has no NULL_BOUNDED branch (4-way: "
                       "INSUFFICIENT/BETTER/WORSE/TIE/UNRESOLVED); "
                       "qaiu/analyze_power.py stats() adds mde>|delta|->NULL_BOUNDED; "
                       "corrected unit applies n_units<3->INSUFFICIENT on top"),
        "ci_width_ratio_rows_over_configs": (
            (as_landed["paired_delta_ci"][1] - as_landed["paired_delta_ci"][0]) /
            (corrected["paired_delta_ci"][1] - corrected["paired_delta_ci"][0])
            if len(usable) >= 3 else None),
        "within_config_noise_log10": {
            "median_stdev": statistics.median(spreads) if spreads else None,
            "max_stdev": spreads[-1] if spreads else None,
            "note": "spread of log10(kernel_us) across ~33 repeats of one config; "
                    "this is measurement noise, not effect",
        },
        "replicates": [str(p.relative_to(REPO)) for p in REPLICATES],
        "environment": {
            "loadavg_1_5_15": [float(x) for x in open("/proc/loadavg").read().split()[:3]],
            "foreign_gpu_job": _foreign_gpu_job(),
        },
        "gate": GATE_CITATION,
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "census": census,
        "configs": per_config,
        "corrected_over_configs": corrected,
        "as_landed_over_rows": as_landed,
        "label_triple": {
            "u5r4_committed_rule": "UNRESOLVED" if as_landed["label"] in ("NULL_BOUNDED", "UNRESOLVED") else as_landed["label"],
            "qaiu_as_landed_rule": as_landed["label"],
            "corrected_unit": corrected["label"],
        },
        "label_rule": ("u5r4/analyze.py:238-247 has no NULL_BOUNDED branch (4-way: "
                       "INSUFFICIENT/BETTER/WORSE/TIE/UNRESOLVED); "
                       "qaiu/analyze_power.py stats() adds mde>|delta|->NULL_BOUNDED; "
                       "corrected unit applies n_units<3->INSUFFICIENT on top"),
        "ci_width_ratio": result["ci_width_ratio_rows_over_configs"],
        "within_config_noise_log10": result["within_config_noise_log10"],
    }, indent=2))


if __name__ == "__main__":
    main()
