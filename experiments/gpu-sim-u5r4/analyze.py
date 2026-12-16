#!/usr/bin/env python3
"""u5r4 analysis: re-measure probe arm under corrected gate."""
import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")
_os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
_os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import json, math, random, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from scripts.grid_limits import grid_capped
sys.path.insert(0, str(REPO / "experiments" / "gpu-sim-8zqr"))

DELTA = 0.10

# load measured rows (prefer in-range v2 if present)
rows_path = HERE / "measured_rows_v2.jsonl"
if not rows_path.exists():
    rows_path = HERE / "measured_rows.jsonl"
rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()]
for r in rows:
    r["_source"] = rows_path.name
print("measured rows:", len(rows), "from", rows_path.name)

sizescale_path = HERE / "measured_rows_sizescale.jsonl"
sizescale_rows = []
if sizescale_path.exists():
    sizescale_rows = [json.loads(l) for l in sizescale_path.read_text().splitlines() if l.strip()]
    for r in sizescale_rows:
        r["_source"] = sizescale_path.name
    print("size-scaling rows:", len(sizescale_rows))

# corrected usable
def new_usable(row):
    kernel_us = row["kernel_us"]
    within = row["within_std_us"]
    residual = row["residual_us"]
    family = row.get("family", "")
    compute_bound = (family in ("gemm_naive", "matmul"))
    if compute_bound and residual > 0:
        threshold = 5 * residual
    else:
        threshold = 5 * max(within, residual) if (within > 0 or residual > 0) else 0.0
    gc = bool(grid_capped(row["grid"]))
    return (kernel_us >= threshold) and (not gc) and (kernel_us > 0)

for r in rows:
    r["corrected_usable"] = bool(new_usable(r))
for r in sizescale_rows:
    r["corrected_usable"] = bool(new_usable(r))

# ---- Configuration-unit restatement (gpu-sim-pm9b / qaiu audit) ----
# A repeat of the same kernel source at the same (size, grid, block) is not an
# independent observation.  The unit of independence is the configuration,
# exactly as qaiu's audit defines it.
def _shape(v):
    return tuple(v) if isinstance(v, (list, tuple)) else (v,)

def _config_sig(row):
    return (row.get("family"), int(row["size"]), _shape(row["grid"]), _shape(row["block"]))

def config_census(rs):
    counts = {}
    for row in rs:
        sig = _config_sig(row)
        counts[sig] = counts.get(sig, 0) + 1
    vals = sorted(counts.values())
    median = 0.0
    if vals:
        n = len(vals)
        median = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
    return {
        "rows": len(rs),
        "distinct_configs": len(counts),
        "max_repeats_of_one_config": vals[-1] if vals else 0,
        "median_repeats": median,
    }

_div_corpus = [r for r in sizescale_rows if r["family"] == "divergent_branch"]
_div_census = config_census(_div_corpus)
_qaiu_path = REPO / "experiments" / "gpu-sim-qaiu" / "metrics.json"
if not _qaiu_path.exists():
    print("ERROR: qaiu cross-check missing:", _qaiu_path)
    raise SystemExit(1)
_qaiu = json.loads(_qaiu_path.read_text())
_qaiu_census = _qaiu["row_vs_config_census"]["v1_prior_arm"]
if any(_qaiu_census[k] != _div_census[k] for k in
       ("rows", "distinct_configs", "max_repeats_of_one_config", "median_repeats")):
    print("QAIU CENSUS MISMATCH: local", _div_census, "qaiu", _qaiu_census)
    raise SystemExit(1)
_qaiu_corrected = _qaiu["corrected_over_configs"]
_effective_n = _qaiu_corrected["n_units"]
if _effective_n != 1 or _qaiu_corrected["label"] != "INSUFFICIENT":
    print("QAIU EFFECTIVE-N MISMATCH:", _qaiu_corrected)
    raise SystemExit(1)
DIVERGENT_REASON = "unit of independence is the configuration, not the row"

# gate pass rates
families = ["gemm_naive", "divergent_branch"]

# arm-selection consistency check
_arm_file = {"gemm_naive": "measured_rows_v2.jsonl", "divergent_branch": "measured_rows_sizescale.jsonl"}
def _arm_rows_src(fam):
    if fam == "gemm_naive":
        return [r for r in rows if r["family"] == fam and r.get("corrected_usable")]
    if fam == "divergent_branch":
        return [r for r in sizescale_rows if r.get("corrected_usable")]
    return []
for fam in families:
    fed_rows = _arm_rows_src(fam)
    sources = set(r.get("_source") for r in fed_rows) if fed_rows else set()
    expected = _arm_file[fam]
    if fed_rows and sources != {expected}:
        print(f"ARM MISMATCH: {fam} fed from {sources} but arm_selection says {expected}")
        raise SystemExit(1)
    if not fed_rows:
        print(f"ARM MISMATCH: {fam} has no usable rows from {expected}")
        raise SystemExit(1)
print("arm-selection consistency: OK")
for fam in families:
    fr = [r for r in rows if r["family"] == fam]
    nu = sum(1 for r in fr if r["corrected_usable"])
    print(fam, "n_total", len(fr), "n_usable", nu, "pass_rate", round(nu/len(fr), 4))

# seen data
seen_rows = [json.loads(l) for l in (REPO / "experiments/gpu-sim-2al/dataset.jsonl").read_text().splitlines()]
seen_families = sorted(set(r["family"] for r in seen_rows))
assert seen_families == ["elementwise", "matmul", "reduction", "softmax", "transpose"], seen_families
# assertion: training families are the 5 seen only (probe families excluded)
assert "gemm_naive" not in seen_families
assert "divergent_branch" not in seen_families
print("seen families (training):", seen_families)

def seen_phys(r):
    fam = r["family"]
    n = r["size"]; b = r["block"]
    if fam == "matmul":
        flops = n * 64.0
    else:
        flops = n
    bm = 2 * n * 4.0
    ai = flops / bm
    grid = min((n + b - 1) // b, 65535)
    waves = grid / 170.0
    return [math.log1p(n), b, bm, flops, ai, grid, waves]

def probe_phys_vec(r):
    p = r["phys"]
    n = p["n"]
    if r["family"] == "gemm_naive":
        flops = p.get("flops", n)
    else:
        flops = n
    bm = 2 * n * 4.0
    ai = flops / bm if bm > 0 else 0.0
    grid = p["grid"]
    waves = p["waves"]
    block = p["block"]
    return [math.log1p(n), block, bm, flops, ai, grid, waves]

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

SEEDS = [0, 1, 2]

def train_gbt(seed):
    # training families: 5 seen only
    train = []
    for fam in seen_families:
        fr = sorted([r for r in seen_rows if r["family"] == fam], key=lambda r: (r["size"], r["block"]))
        cut = int(0.8 * len(fr))
        train.extend(fr[:cut])
    Xtr = np.array([seen_phys(r) for r in train], dtype=np.float32)
    ytr = np.array([r["y"] for r in train], dtype=np.float32)
    g = HistGradientBoostingRegressor(max_iter=300, max_depth=6, learning_rate=0.05,
                                      min_samples_leaf=5, random_state=seed)
    g.fit(Xtr, ytr)
    return g, train

def train_ridge():
    train = []
    for fam in seen_families:
        fr = sorted([r for r in seen_rows if r["family"] == fam], key=lambda r: (r["size"], r["block"]))
        cut = int(0.8 * len(fr))
        train.extend(fr[:cut])
    Xtr = np.array([seen_phys(r) for r in train], dtype=np.float32)
    ytr = np.array([r["y"] for r in train], dtype=np.float32)
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd == 0] = 1
    Xtrn = (Xtr - mu) / sd
    rr = Ridge(); rr.fit(Xtrn, ytr)
    return rr, mu, sd

ridge, mu_r, sd_r = train_ridge()

def eval_model(model, rows, phys_fn, is_ridge=False):
    Xte = np.array([phys_fn(r) for r in rows], dtype=np.float32)
    if is_ridge:
        Xten = (Xte - mu_r) / sd_r
        pred = model.predict(Xten)
    else:
        pred = model.predict(Xte)
    yte = np.array([r["y"] if "y" in r else math.log(r["kernel_us"]) for r in rows], dtype=np.float32)
    mae = float(np.mean(np.abs(pred - yte)))
    return mae, pred.tolist(), yte.tolist()

def bootstrap_paired(preds_gbt, preds_floor, ytrue, n_boot=1000, seed=0):
    rng = random.Random(seed)
    errs_gbt = [abs(preds_gbt[i]-ytrue[i]) for i in range(len(ytrue))]
    errs_floor = [abs(preds_floor[i]-ytrue[i]) for i in range(len(ytrue))]
    deltas = [errs_gbt[i]-errs_floor[i] for i in range(len(ytrue))]
    n = len(deltas)
    boots = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(sum(deltas[i] for i in idx)/n)
    boots.sort()
    return boots[int(0.025*n_boot)], boots[int(0.975*n_boot)], sum(deltas)/n

# seen CV reference
seen_gbt_maes = []
for seed in SEEDS:
    g, _ = train_gbt(seed)
    # test seen
    test_seen = []
    for fam in seen_families:
        fr = sorted([r for r in seen_rows if r["family"] == fam], key=lambda r: (r["size"], r["block"]))
        cut = int(0.8 * len(fr))
        test_seen.extend(fr[cut:])
    mae, _, _ = eval_model(g, test_seen, seen_phys)
    seen_gbt_maes.append(mae)
seen_gbt_mae = float(np.mean(seen_gbt_maes))
# floor
test_seen = []
for fam in seen_families:
    fr = sorted([r for r in seen_rows if r["family"] == fam], key=lambda r: (r["size"], r["block"]))
    cut = int(0.8 * len(fr))
    test_seen.extend(fr[cut:])
floor_mae_seen, _, _ = eval_model(ridge, test_seen, seen_phys, is_ridge=True)
seen_floor_mae = float(floor_mae_seen)

# MDE helper: half-width of bootstrap CI of paired delta (log space)
def mde_at_n(preds_gbt, preds_floor, ytrue):
    lo, hi, mean = bootstrap_paired(preds_gbt, preds_floor, ytrue, 1000, 0)
    return (hi - lo) / 2.0

# per-family arm selection: gemm_naive uses v2 (grid covers MxN); divergent uses size-scaling
def _arm_rows(fam):
    if fam == "gemm_naive":
        return [r for r in rows if r["family"] == fam and r["corrected_usable"]]
    if fam == "divergent_branch":
        return [r for r in sizescale_rows if r["corrected_usable"]]
    return [r for r in rows if r["family"] == fam and r["corrected_usable"]]

results = {"per_family": {}, "seen_reference": {"gbt_mae": seen_gbt_mae, "floor_mae": seen_floor_mae}}
per_family_verdicts = {}
for fam in families:
    usable_rows = _arm_rows(fam)
    n_usable = len(usable_rows)
    arm_name = "v2 (in-range, grid covers MxN)" if fam == "gemm_naive" else "size-scaling (grid=ceil(n/256))"
    _arm_total = len([r for r in (rows if fam=="gemm_naive" else sizescale_rows) if r["family"] == fam]) if (fam=="gemm_naive" or sizescale_rows) else len([r for r in rows if r["family"]==fam])
    gate_pass_rate = n_usable / _arm_total if _arm_total else 0.0
    # seeds
    seed_maes_gbt = []
    seed_maes_floor = []
    for seed in SEEDS:
        g, _ = train_gbt(seed)
        mae_g, _, _ = eval_model(g, usable_rows, probe_phys_vec)
        mae_f, _, _ = eval_model(ridge, usable_rows, probe_phys_vec, is_ridge=True)
        seed_maes_gbt.append(mae_g)
        seed_maes_floor.append(mae_f)
    g0, _ = train_gbt(0)
    mae_g0, preds_g0, ytrue = eval_model(g0, usable_rows, probe_phys_vec)
    mae_f0, preds_f0, _ = eval_model(ridge, usable_rows, probe_phys_vec, is_ridge=True)
    paired_lo, paired_hi, paired_mean = bootstrap_paired(preds_g0, preds_f0, ytrue, 1000, 0)
    gbt_mae = float(np.mean(seed_maes_gbt))
    floor_mae = float(np.mean(seed_maes_floor))
    deg = gbt_mae / seen_gbt_mae if seen_gbt_mae > 0 else None
    mde = mde_at_n(preds_g0, preds_f0, ytrue)
    # four-way label (row level)
    if n_usable < 3:
        label = "INSUFFICIENT"
    elif paired_hi < 0:
        label = "BETTER"
    elif paired_lo > DELTA:
        label = "WORSE"
    elif paired_hi <= DELTA:
        label = "TIE"
    else:
        label = "UNRESOLVED"
    # Restated at the configuration unit for divergent_branch (gpu-sim-pm9b):
    # 43 usable rows come from 5 configurations (effective n=1 under qaiu's
    # supermajority rule), so the precision-bearing label is INSUFFICIENT.
    if fam == "divergent_branch":
        label = "INSUFFICIENT"
    rec = {
        "n_total": _arm_total,
        "n_usable": n_usable,
        "gate_pass_rate": round(gate_pass_rate, 4),
        "gbt_mae": gbt_mae,
        "floor_mae": floor_mae,
        "gbt_mae_seed0": mae_g0,
        "floor_mae_seed0": mae_f0,
        "paired_delta_mean": paired_mean,
        "paired_delta_ci": [paired_lo, paired_hi],
        "label": label,
        "degradation_factor_gbt": deg,
        "achieved_n_mde_log": round(mde, 6),
        "mde_exceeds_effect": bool(mde > abs(paired_mean)),
    }
    if fam == "divergent_branch":
        rec.update({
            "n_configurations": _div_census["distinct_configs"],
            "n_effective_configurations": _effective_n,
            "n_units": _effective_n,
            "source_corpus": "measured_rows_sizescale.jsonl",
            "ci_factor_sqrt_rows_over_configs": math.sqrt(n_usable / _div_census["distinct_configs"]),
            "ci_factor_note": "sqrt(43/5) ~= 2.93x; row-level CI width is understated by this factor",
            "unit_of_independence": "configuration",
            "label_reason": DIVERGENT_REASON,
            "superseding_note": "supersedes the landed row-level label/n_usable claim; all row-level numeric values are unchanged",
            "row_level_arithmetic_preserved": True,
        })
    results["per_family"][fam] = rec
    per_family_verdicts[fam] = label

# aggregate verdict (same rule as stageD)
labels = list(per_family_verdicts.values())
if any(l == "WORSE" for l in labels):
    agg = "DOES_NOT_GENERALIZE"
elif any(l == "UNRESOLVED" for l in labels) or any(l == "INSUFFICIENT" for l in labels):
    agg = "INCONCLUSIVE"
else:
    max_deg = max(results["per_family"][f]["degradation_factor_gbt"] for f in families)
    if max_deg > 2.0:
        agg = "GENERALIZES_WITH_DEGRADATION"
    else:
        agg = "GENERALIZES"

# size distribution side-by-side
def size_stats(rs):
    if not rs:
        return {"min": None, "median": None, "max": None, "n": 0}
    ns = sorted(r["size"] for r in rs)
    return {"min": ns[0], "median": ns[len(ns)//2], "max": ns[-1], "n": len(ns)}
seen_sizes = [r["size"] for r in seen_rows]
results["size_distribution"] = {
    "probe_in_range": {fam: size_stats(_arm_rows(fam)) for fam in families},
    "seen_corpus": {"min": min(seen_sizes), "median": sorted(seen_sizes)[len(seen_sizes)//2], "max": max(seen_sizes), "n": len(seen_sizes)},
}
results["aggregate_verdict"] = agg
results["verdict"] = agg
results["arm_selection"] = {
    "gemm_naive": "v2 in-range rows (grid covers MxN; valid)",
    "divergent_branch": "size-scaling rows (grid=ceil(n/256), block=256; valid)",
}
results["rejected_arms"] = {
    "measured_rows.jsonl": {"valid_for": [], "rejected_for": ["gemm_naive", "divergent_branch"], "reason": "out-of-range 1K-65K", "n_range": "1K-65K"},
    "measured_rows_v2.jsonl": {"valid_for": ["gemm_naive"], "rejected_for": ["divergent_branch"], "reason": "grid scales with size (does not cover n) for divergent", "n_range": "1M-268M"},
    "measured_rows_holdgrid.jsonl": {"valid_for": [], "rejected_for": ["divergent_branch"], "reason": "hold-grid, 0/56 usable (1 elem/thread, no grid-stride loop)", "n_range": "1M-16M"},
}
results["verdict_rule_version"] = "delta-0.10-v1"
results["provenance"] = "FRESH rows measured under the corrected gate (rule from 4r9k via scripts/grid_limits.grid_capped); does not reuse 8zqr probe rows."

# four-way verdict per family already in label; add four_way_verdicts
results["four_way_verdicts"] = {f: results["per_family"][f]["label"] for f in families}

# ---- Size-scaling arm (PI direction): divergent_branch with grid=ceil(n/256), block=256 ----
sizescale_path = HERE / "measured_rows_sizescale.jsonl"
size_scaling_arm = None
if sizescale_path.exists():
    ss_rows = [json.loads(l) for l in sizescale_path.read_text().splitlines() if l.strip()]
    for r in ss_rows:
        r["corrected_usable"] = bool(new_usable(r))
    ss_usable = [r for r in ss_rows if r["corrected_usable"]]
    ss_total = len(ss_rows)
    ss_pass = len(ss_usable) / ss_total if ss_total else 0.0
    # verdict on size-scaling arm (divergent_branch only)
    if len(ss_usable) >= 3:
        g0, _ = train_gbt(0)
        mae_g0, preds_g0, ytrue_ss = eval_model(g0, ss_usable, probe_phys_vec)
        mae_f0, preds_f0, _ = eval_model(ridge, ss_usable, probe_phys_vec, is_ridge=True)
        lo, hi, mean = bootstrap_paired(preds_g0, preds_f0, ytrue_ss, 1000, 0)
        mde_ss = mde_at_n(preds_g0, preds_f0, ytrue_ss)
        # Configuration-unit verdict (gpu-sim-pm9b): 43 usable rows are
        # 5 configurations, effective n=1 -> INSUFFICIENT.  The row-level
        # arithmetic above is preserved; only the label is restated.
        ss_label = "INSUFFICIENT"
        gbt_ss = float(np.mean([eval_model(train_gbt(s)[0], ss_usable, probe_phys_vec)[0] for s in SEEDS]))
        floor_ss = float(np.mean([eval_model(ridge, ss_usable, probe_phys_vec, is_ridge=True)[0] for s in SEEDS]))
        deg_ss = gbt_ss / seen_gbt_mae if seen_gbt_mae > 0 else None
    else:
        ss_label = "UNMEASURABLE"; gbt_ss = None; floor_ss = None; deg_ss = None
        lo, hi, mean = None, None, None; mde_ss = None
    size_scaling_arm = {
        "arm": "size-scaling (grid=ceil(n/256), block=256, n 1M-16M)",
        "n_total": ss_total,
        "n_usable": len(ss_usable),
        "gate_pass_rate": round(ss_pass, 4),
        "n_configurations": _div_census["distinct_configs"],
        "n_effective_configurations": _effective_n,
        "n_units": _effective_n,
        "source_corpus": "measured_rows_sizescale.jsonl",
        "ci_factor_sqrt_rows_over_configs": math.sqrt(len(ss_usable) / _div_census["distinct_configs"]) if ss_usable else None,
        "ci_factor_note": "sqrt(43/5) ~= 2.93x; row-level CI width is understated by this factor",
        "unit_of_independence": "configuration",
        "label_reason": DIVERGENT_REASON,
        "superseding_note": "supersedes the landed row-level label/n_usable claim; all row-level numeric values are unchanged",
        "row_level_arithmetic_preserved": True,
        "gbt_mae": gbt_ss,
        "floor_mae": floor_ss,
        "paired_delta_ci": [lo, hi] if lo is not None else None,
        "paired_delta_mean": mean,
        "label": ss_label,
        "degradation_factor_gbt": deg_ss,
        "achieved_n_mde_log": (round(mde_ss, 6) if mde_ss is not None else None),
        "size_distribution": size_stats(ss_usable) if ss_usable else None,
    }
    print("size-scaling arm:", ss_total, "rows,", len(ss_usable), "usable,", ss_label,
          "(configs:", _div_census["distinct_configs"], "effective:", _effective_n, ")")

# ---- Occupancy arm (hold-grid): fixed grid 16384, n 1M-16M ----
hold_path = HERE / "measured_rows_holdgrid.jsonl"
occupancy_arm = None
if hold_path.exists():
    hold_rows = [json.loads(l) for l in hold_path.read_text().splitlines() if l.strip()]
    for r in hold_rows:
        r["corrected_usable"] = bool(new_usable(r))
    hold_usable = [r for r in hold_rows if r["corrected_usable"]]
    occupancy_arm = {
        "arm": "occupancy (fixed grid 16384, n 1M-16M; 1 elem/thread, no grid-stride loop)",
        "n_total": len(hold_rows),
        "n_usable": len(hold_usable),
        "gate_pass_rate": round(len(hold_usable)/len(hold_rows),4) if hold_rows else 0.0,
        "label": "UNMEASURABLE" if len(hold_usable) < 3 else "INSUFFICIENT",
        "size_distribution": size_stats(hold_usable) if hold_usable else {"n":0},
        "note": "0/56 usable: kernel is one element per thread with no grid-stride loop; declared size is decorative. Not a size-scaling measurement.",
    }
    print("occupancy arm:", len(hold_rows), "rows,", len(hold_usable), "usable")

results["size_scaling_arm"] = size_scaling_arm
results["occupancy_arm"] = occupancy_arm

# Cross-check qaiu's reproduction values against the numbers just computed.
_div = results["per_family"]["divergent_branch"]
_qrow = _qaiu["as_landed_over_rows"]
if not (math.isclose(_div["gbt_mae"], _qrow["gbt_mae"], rel_tol=0, abs_tol=1e-12)
        and math.isclose(_div["floor_mae"], _qrow["floor_mae"], rel_tol=0, abs_tol=1e-12)
        and math.isclose(_div["paired_delta_mean"], _qrow["paired_delta_mean"], rel_tol=0, abs_tol=1e-12)
        and all(math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
                for a, b in zip(_div["paired_delta_ci"], _qrow["paired_delta_ci"]))
        and round(_qrow["mde_log"], 6) == _div["achieved_n_mde_log"]):
    print("QAIU ROW-VALUE MISMATCH: local", _div, "qaiu", _qrow)
    raise SystemExit(1)
if size_scaling_arm["label"] != "INSUFFICIENT" or results["per_family"]["divergent_branch"]["label"] != "INSUFFICIENT":
    print("RESTATEMENT LABEL MISMATCH")
    raise SystemExit(1)
results["restatement"] = {
    "bead": "gpu-sim-pm9b",
    "supersedes": "gpu-sim-u5r4 divergent_branch row-level label/n_usable as independent precision",
    "unit_of_independence": "configuration",
    "reason": DIVERGENT_REASON,
    "n_configurations": _div_census["distinct_configs"],
    "n_effective_configurations": _effective_n,
    "n_units": _effective_n,
    "source_corpus": "measured_rows_sizescale.jsonl",
    "effective_configurations": {
        "total_distinct": _div_census["distinct_configs"],
        "supermajority_usable": _effective_n,
        "rule": "qaiu pooled 3 replicates, per-configuration supermajority (>= 2/3 repeats pass); exactly 16M passes the rule",
    },
    "ci_factor_sqrt_rows_over_configs": math.sqrt(len(ss_usable) / _div_census["distinct_configs"]),
    "ci_factor_note": "sqrt(43/5) ~= 2.93x; the row-level CI width over 43 near-duplicate rows is understated by this factor",
    "superseding_note": "Restates the landed gpu-sim-u5r4 divergent_branch/size_scaling_arm label as INSUFFICIENT at the configuration unit; all row-level numbers are preserved unchanged and qaiu's reproduction values are kept as the cross-check.",
    "numbers_preserved": True,
    "preserved_fields": [
        "n_total", "n_usable", "gate_pass_rate", "gbt_mae", "floor_mae",
        "paired_delta_mean", "paired_delta_ci", "degradation_factor_gbt",
        "achieved_n_mde_log", "mde_exceeds_effect",
    ],
    "qaiu_cross_check": {
        "source": "experiments/gpu-sim-qaiu/metrics.json",
        "census": _div_census,
        "as_landed_over_rows": {
            k: _qrow[k] for k in ("n_units", "gbt_mae", "floor_mae",
                                  "paired_delta_mean", "paired_delta_ci",
                                  "mde_log", "label")
        },
        "corrected_over_configs": _qaiu_corrected,
    },
}


# write
import os as _os
_u5r4_out = _os.environ.get("U5R4_OUT")
if not _u5r4_out:
    print("ERROR: U5R4_OUT is required (no default; refusing to write into the committed artifact dir)")
    raise SystemExit(2)
out_dir = Path(_u5r4_out)
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / "stageD_results.json"
out.write_text(json.dumps(results, indent=2) + "\n")
mout = out_dir / "metrics.json"
mout.write_text(json.dumps(results, indent=2) + "\n")
print("aggregate:", agg)
for f in families:
    r = results["per_family"][f]
    print(f, "n=", r["n_usable"], "pass_rate=", r["gate_pass_rate"], "gbt=", round(r["gbt_mae"],4), "floor=", round(r["floor_mae"],4), "deg=", round(r["degradation_factor_gbt"],2), "label=", r["label"], "mde=", r["achieved_n_mde_log"])
# assertion: training families only seen
assert all(f not in ("gemm_naive","divergent_branch") for f in seen_families)
print("ASSERTION OK: GBT trained on 5 seen families only")
