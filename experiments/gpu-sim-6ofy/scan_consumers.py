#!/usr/bin/env python3
"""gpu-sim-6ofy CONSUMERS: who reads the residual, and what `RESIDUAL_US = 1.184` does to them.

WHY THIS EXISTS (PI ruling 2026-12-07): a change to a shared constant that moves other artifacts'
numbers without saying so is the offence this bead was filed against. So every file in this tree that
can see the residual is listed here with a verdict, and the verdicts that are arithmetic are COMPUTED
from the consumer's own committed rows rather than asserted:

  * `moves_now`: does THIS COMMIT change the consumer's committed numbers? (Almost always no: they
    either carry their own table or read the residual out of row columns that were written before
    this commit.)
  * `rederived_at_1_184`: if the consumer's derived columns are re-derived under the new constant,
    how many cells change verdict? This is the number the consumer's owner has to look at -- it is
    the cross-bead consequence, not a prediction about this commit.

The file list is not hand-guessed: the scanner greps the tree for the two ways to see the residual
(`nearest_residual` / a `RESIDUAL` table / importing measure.py) and every hit must be classified, or
the scan fails. The PI's own grep list is in here too, including the four files whose match is the
substring `import measurement_stats` rather than an import of `measure`.

Usage:
    python3 scan_consumers.py --write    # rewrite consumers.json from the tree
    python3 scan_consumers.py --check    # recompute and compare with the committed bytes
"""
import argparse
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
NEW_RESIDUAL_US = 1.184

# The PI's measured list, in full, with what it actually is. Four of the nine are grep artefacts:
# `import measurement_stats` / `import measure_contention` contain the substring "import measure".
PI_LIST = [
    "experiments/gpu-sim-u2o.6.1.1/bisect_run_kernel.py",
    "experiments/gpu-sim-u2o.6.1.1/verify_harness.py",
    "experiments/gpu-sim-u2o.6.6.3/preflight_static.py",
    "experiments/gpu-sim-u2o.6.6/dose_analyze.py",
    "experiments/gpu-sim-1jf/compute_metrics.py",
    "experiments/gpu-sim-8zqr/parse_powered.py",
    "experiments/gpu-sim-8zqr/measure.py",
    "experiments/gpu-sim-4r9k/gen_ac3.py",
    "experiments/gpu-sim-nlgf/measure_power.py",
]

# How to read each consumer's committed rows. Every entry names the columns the consumer itself
# stores, so the recomputation is the consumer's rule and not a house rule imposed on it.
ROW_SOURCES = {
    "experiments/gpu-sim-1jf/metrics.json": {
        "kind": "dict_list", "list_key": "rows", "population": "rows", "within": "within_std_us",
        "residual": "residual_us", "family": "family", "grid_capped": "grid_capped",
        # 1jf's rule has no compute-bound branch (compute_metrics.py:47)
        "compute_bound": False},
    "experiments/gpu-sim-8zqr/powered_rows.jsonl": {
        "kind": "jsonl", "within": "within_std_us", "residual": "residual_us",
        "family": "family", "grid_capped": "grid_capped", "compute_bound": True},
    "experiments/gpu-sim-bk9/metrics.json": {
        "kind": "dict_list", "list_key": "cells", "population": "cells", "within": "within_process_std_us",
        "residual": "residual_661_us", "family": "family", "grid_capped": "grid_capped",
        # bk9's stated rule (metrics.json:threshold_rule) has no compute-bound branch
        "compute_bound": False},
    "experiments/gpu-sim-nlgf/measured_rows_sizescale_power.jsonl": {
        "kind": "jsonl", "within": "within_std_us", "residual": "residual_us",
        "family": "family", "grid_capped": "grid_capped", "compute_bound": True},
    "experiments/gpu-sim-4r9k/measured_gemm.jsonl": {
        "kind": "gate_decision_jsonl"},
}

CLI_INVOKERS = [
    "experiments/gpu-sim-4r9k/measure_gemm.sh",
    "experiments/gpu-sim-5uu9/measure_13th.sh",
    "experiments/gpu-sim-5uu9/measure_power.sh",
    "experiments/gpu-sim-q9zk/run.sh",
    "experiments/gpu-sim-u5r4/measure_all.sh",
    "experiments/gpu-sim-u5r4/measure_holdgrid.sh",
    "experiments/gpu-sim-u5r4/measure_sizescale.sh",
    "experiments/gpu-sim-u5r4/measure_v2.sh",
    "experiments/gpu-sim-qaiu/measure_power.sh",
    "experiments/gpu-sim-qaiu/measure_replicates.sh",
]

# KINDS, and what each asserts about the file's authority over the residual. The distinction that
# matters is PRODUCTION vs VERIFICATION: a file that decides admissions in a published artifact is a
# production consumer, and a file that re-derives such a rule in order to CHECK it is not -- it must be
# listed (an inventory with a hole is not an inventory) but must never inflate the production count.
#   code_under_test       -- the file the measured constant lives in
#   imports_constant      -- imports the measured constant and uses it (production)
#   own_table_copy        -- keeps its own copy of the table; NONE LEFT after gpu-sim-gzct
#   row_column_reader     -- reads a stored residual_us column, never the constant
#   cli_invoker           -- runs measure.py as a program
#   verification_replica  -- a VERIFICATION REPLICA: re-derives a consumer's admission rule against
#                            that consumer's stored rows to prove the consumer agrees with the one
#                            source. It decides no admission in any published artifact.
CONSUMERS = [
    {"path": "experiments/gpu-sim-8zqr/measure.py", "kind": "code_under_test",
     "obtains_residual": "RESIDUAL_US (this commit's change)",
     "moves_now": True,
     "why": "the constant IS this file; every row measure.py writes from now on carries residual_us = "
            "1.184 instead of the deleted table's 0.004-0.078. Its committed rows are not rewritten: "
            "experiments/gpu-sim-8zqr/metrics.json is a closed record of run-time rows."},
    {"path": "experiments/gpu-sim-1jf/compute_metrics.py", "kind": "imports_constant",
     "rows": "experiments/gpu-sim-1jf/metrics.json",
     "obtains_residual": "`from measure import RESIDUAL_US, nearest_residual` (gpu-sim-gzct); the copy "
                         "this file used to carry is gone",
     "moves_now": False,
     "why": "gpu-sim-gzct replaced its own RESIDUAL_661 table with an import of the one source, so a "
            "future run records 1.184. Its committed rows keep the residual they were computed with "
            "and its record is not rewritten."},
    {"path": "experiments/gpu-sim-8zqr/parse_powered.py", "kind": "imports_constant",
     "rows": "experiments/gpu-sim-8zqr/powered_rows.jsonl",
     "obtains_residual": "`from measure import RESIDUAL_US, nearest_residual`, one file away in the "
                         "same directory (gpu-sim-gzct)",
     "moves_now": False,
     "why": "gpu-sim-gzct removed the deliberate copy, so powered_rows.jsonl regenerated today would "
            "carry 1.184. The committed rows are 4r9k's input and are NOT rewritten: re-deriving that "
            "stored column is gpu-sim-fl42's subject."},
    {"path": "experiments/gpu-sim-bk9/compute_metrics.py", "kind": "imports_constant",
     "rows": "experiments/gpu-sim-bk9/metrics.json",
     "obtains_residual": "`from measure import RESIDUAL_US, RESIDUAL_MEASURED_BY, nearest_residual`; it "
                         "now records residual_us + residual_source instead of exporting its own dict",
     "moves_now": False,
     "why": "gpu-sim-gzct removed bk9's copy, which is the fourth one the first count missed; its "
            "record names the measurement instead of carrying a dict, and its committed cells are not "
            "rewritten."},
    {"path": "experiments/gpu-sim-nlgf/measure_power.py", "kind": "imports_constant",
     "rows": "experiments/gpu-sim-nlgf/measured_rows_sizescale_power.jsonl",
     "obtains_residual": "`from measure import RESIDUAL_US, nearest_residual` (gpu-sim-gzct)",
     "moves_now": False,
     "why": "gpu-sim-gzct re-pointed it, so a future run of this device script records 1.184; its "
            "committed rows were measured under the old constant and are not rewritten."},
    {"path": "experiments/gpu-sim-4r9k/gen_ac3.py", "kind": "imports_constant",
     "rows": "experiments/gpu-sim-4r9k/measured_gemm.jsonl",
     "obtains_residual": "`from measure import LAUNCH_FACTOR, nearest_residual` (gpu-sim-fl42): live "
                         "new_usable calls nearest_residual(row['size']); old_usable reads the legacy "
                         "stored residual only for the labelled BEFORE comparison",
     "moves_now": False,
     "why": "FIXED by gpu-sim-fl42: the dead import is gone and every live threshold/admission is "
            "re-derived from kernel_us / within_std_us / size through nearest_residual(size); "
            "the stored residual survives only as a labelled BEFORE limb (1jf live 400/807 vs old 673)."},
    {"path": "experiments/gpu-sim-4r9k/run.sh", "kind": "imports_constant",
     "rows": "experiments/gpu-sim-4r9k/measured_gemm.jsonl",
     "obtains_residual": "`from measure import gate_decision, nearest_residual, RESIDUAL_US, "
                         "LAUNCH_FACTOR` (gpu-sim-fl42); gate_decision derives the residual from size",
     "moves_now": False,
     "why": "FIXED by gpu-sim-fl42: it re-derives live admission from kernel_us/within_std_us/size "
            "and asserts live_usable == 20 (was the stale == 24); the superseded deleted-table 24/24 "
            "is printed only as a labelled BEFORE comparison."},
    {"path": "experiments/gpu-sim-4r9k/gen_metrics.py", "kind": "imports_constant",
     "obtains_residual": "`import measure` and calls measure.nearest_residual(size), LAUNCH_FACTOR, "
                         "RESIDUAL_US and measure.gate_decision (gpu-sim-fl42)",
     "moves_now": False,
     "why": "NEW production consumer in gpu-sim-fl42: it publishes 4r9k's own live record "
            "(metrics.json) by re-deriving every threshold/admission from the committed raw columns "
            "with a tolerance; the stored columns are provenance-only and the superseded "
            "deleted-table 24/24 stays labelled BEFORE."},
    {"path": "experiments/gpu-sim-4r9k/gen_decision_table.py", "kind": "imports_constant",
     "rows": "experiments/gpu-sim-4r9k/measured_gemm.jsonl",
     "obtains_residual": "`from measure import LAUNCH_FACTOR, RESIDUAL_US, nearest_residual` "
                         "(gpu-sim-fl42): every live threshold/admission comes from nearest_residual(size)",
     "moves_now": False,
     "why": "REWRITTEN production consumer in gpu-sim-fl42: gen_decision_table.py existed on main "
            "and was rewritten to re-derive each threshold/admission from the committed kernel_us / "
            "within_std_us / size and the actual grid (gen_metrics.py is the new file); it never "
            "reads a stored residual column for live admission, and labels the superseded "
            "deleted-table 24/24 BEFORE number."},
    {"path": "experiments/gpu-sim-fl42/gen_metrics.py", "kind": "verification_replica",
     "obtains_residual": "`import measure` and calls measure.nearest_residual(size), LAUNCH_FACTOR, "
                         "RESIDUAL_US and measure.gate_decision (gpu-sim-fl42)",
     "moves_now": False,
     "why": "VERIFICATION REPLICA, not a production admission consumer: it re-derives 4r9k's "
            "thresholds/admissions and the AC3 counts from committed rows with a tolerance to "
            "publish the gpu-sim-fl42 record proving 4r9k now agrees with the one source; listed "
            "rather than exempted so the inventory has no hole and the production count stays honest."},
    {"path": "experiments/gpu-sim-fl42/run.sh", "kind": "verification_replica",
     "obtains_residual": "runs gen_metrics.py (which calls measure.nearest_residual(size)) as the "
                         "artifact's measuring mode",
     "moves_now": False,
     "why": "the measuring entry point of gpu-sim-fl42's verification record; it re-derives no "
            "production admission itself and keeps the 4r9k superseded deleted-table 24/24 labelled "
            "BEFORE. Listed so the scan finds no hole."},

    {"path": "experiments/gpu-sim-gzct/gen_metrics.py", "kind": "verification_replica",
     "obtains_residual": "measure.RESIDUAL_US and measure.RESIDUAL_MEASURED_BY, and `_nlgf_rule(row, "
                         "residual)` -- a replica of nlgf's admission rule",
     "moves_now": False,
     "why": "a VERIFICATION REPLICA, not a production consumer: it re-derives nlgf's admission rule "
            "against nlgf's stored rows to prove the importer agrees with the one source, and it "
            "decides no admission in any published artifact. Listed rather than exempted so the "
            "inventory has no hole; its kind keeps it out of the production count."},
    {"path": "experiments/gpu-sim-21no/gen_metrics.py", "kind": "not_a_residual_consumer",
     "obtains_residual": "nothing -- it PROBES measure.py for a helper named robust_sigma_us and "
                         "records whether that function exists",
     "moves_now": False,
     "why": "the probe is about the session-sigma estimator, not the residual; this commit neither adds "
            "nor removes robust_sigma_us, so its recorded 'does not exist in this tree at this commit' "
            "string stays true. Listed because the scan found it, not because it reads the constant."},
    {"path": "experiments/gpu-sim-u5r4/analyze.py", "kind": "row_column_reader",
     "rows": "u5r4:all",
     "obtains_residual": "row['residual_us'] (line 41-47)",
     "moves_now": False,
     "why": "reads the column, never the constant; nothing moves until its rows are re-measured."},
    {"path": "experiments/gpu-sim-qfgy/gen_metrics.py", "kind": "imports_constant",
     "obtains_residual": "loads experiments/gpu-sim-8zqr/measure.py by path and calls "
                         "nearest_residual(size), and records RESIDUAL_US / RESIDUAL_MEASURED_BY",
     "moves_now": False,
     "why": "PRODUCTION: it derives gpu-sim-qfgy's published admission counts. It reads no stored "
            "residual_us column -- every threshold is recomputed from the rows' within_std_us/session sigma and size "
            "through the imported contract -- so nothing it writes depends on a copy of the table. The "
            "deleted table appears in it ONLY as SUPERSEDED_TABLE_MS, quoted from measure.py's "
            "provenance comment and labelled as the superseded instrument for the PRE-FIX limb (row i); "
            "the unit-correct limbs call the contract. Its counts move only when the ROWS move."},
    {"path": "experiments/gpu-sim-qfgy/remeasure.sh", "kind": "cli_invoker",
     "obtains_residual": "runs BOTH limbs as programs: `git show main:.../measure.py` into "
                         "$QFGY_OUT/measure_before.py (BEFORE) and this tree's measure.py (AFTER)",
     "moves_now": False,
     "why": "NEW on this branch, so nothing it does MOVES: it is listed because the scan found it and "
            "because its output is the one invoker's rows COMMITTED here. "
            "the pair rows were measured before gpu-sim-6ofy landed, so their residual_us column is the "
            "deleted table's 0.004-0.078. That is why the record re-derives every derived column through "
            "the live contract instead of reading it, and why gen_metrics.py refuses the stored column. A "
            "re-run today would record 1.184 in the AFTER limb and main's copy in the BEFORE limb."},
    {"path": "experiments/gpu-sim-injp/audit_copy_safe.py", "kind": "not_a_consumer",
     "moves_now": False,
     "obtains_residual": "nothing -- the scanner matched the path string "
                         "`experiments/gpu-sim-8zqr/measure.py` inside an EXCLUSIONS "
                         "observed-value signature for gpu-sim-21no",
     "why": "the path appears only as a literal substring of the checker output the audit "
            "matches to detect a stale called-module value; the file never imports measure.py, "
            "calls nearest_residual, or reads/writes residual_us. Listed so the inventory has no "
            "hole; its kind keeps it out of the production count."},
] + [
    {"path": p, "kind": "cli_invoker", "moves_now": False,
     "obtains_residual": "runs `python3 experiments/gpu-sim-8zqr/measure.py` as a program",
     "why": "not executed by this commit; its NEXT run records residual_us = 1.184 in its rows, which "
            "is the intended effect, and its record is then the row file's."}
    for p in CLI_INVOKERS
] + [
    {"path": p, "kind": "not_a_consumer", "moves_now": False,
     "obtains_residual": "nothing -- the PI's grep matched the substring 'import measure' in "
                         "`import measurement_stats` / `import measure_contention`",
     "why": "never references nearest_residual or a RESIDUAL table; listed so the record answers the "
            "PI's list item by item rather than by omission"}
    for p in PI_LIST[:4]
]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_rows(spec_path, spec):
    path = ROOT / spec_path
    if not path.exists():
        raise SystemExit(f"consumer row file missing: {spec_path}")
    if spec["kind"] == "gate_decision_jsonl":
        sys.path.insert(0, str(ROOT / "experiments" / "gpu-sim-8zqr"))
        sys.path.insert(0, str(ROOT))
        mod = _measure_module()
        return [json.loads(l) for l in path.read_text().splitlines() if l.strip()], mod
    if spec["kind"] == "jsonl":
        return [json.loads(l) for l in path.read_text().splitlines() if l.strip()], None
    if spec["kind"] == "dict_list":
        return json.loads(path.read_text())[spec["list_key"]], None
    raise SystemExit(f"unknown row source kind {spec['kind']} for {spec_path}")


def _measure_module():
    import importlib.util
    path = ROOT / "experiments" / "gpu-sim-8zqr" / "measure.py"
    spec = importlib.util.spec_from_file_location("sixofy_consumers_measure", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _usable(row, spec, residual_us):
    """The consumer's own rule, applied to the consumer's own columns."""
    from scripts.grid_limits import grid_capped as grid_capped_fn
    kernel = row.get("kernel_us")
    within = row.get(spec["within"], 0.0) or 0.0
    family = row.get(spec.get("family", "family"), "") or ""
    if kernel is None:
        return None
    compute_bound = bool(spec.get("compute_bound", False)) and family in ("gemm_naive", "matmul")
    if compute_bound and residual_us > 0:
        threshold = 5.0 * residual_us
    else:
        threshold = 5.0 * max(within, residual_us) if (within > 0 or residual_us > 0) else 0.0
    gc = row.get(spec.get("grid_capped", "grid_capped"))
    if gc is None:
        gc = bool(grid_capped_fn(row.get("grid", [0, 0, 0])))
    return bool(kernel > 0 and not gc and kernel >= threshold)


def _rederive(spec_path, spec):
    rows, mod = _load_rows(spec_path, spec)
    if spec["kind"] == "gate_decision_jsonl":
        now = sum(1 for r in rows if mod.gate_decision(r)[0])
        then = 0
        for r in rows:
            r2 = dict(r)
            r2["residual_us"] = NEW_RESIDUAL_US
            then += bool(mod.gate_decision(r2)[0])
        flips = sum(1 for r in rows
                    if mod.gate_decision(r)[0] != mod.gate_decision(dict(r, residual_us=NEW_RESIDUAL_US))[0])
    else:
        # The consumer's OWN committed verdict is the 'now' side wherever it stored one: re-deriving
        # it would let this scanner's reading of the rule stand in for the consumer's, and the point of
        # the section is what the CONSUMER says. `rule_reproduces_stored` then reports whether the
        # stored verdicts are reachable from the columns at all -- a False there is a finding about the
        # consumer, not something to hide by choosing a friendlier rule.
        has_stored = all("target_usable" in r for r in rows)
        now = then = flips = old_rederived = 0
        for r in rows:
            old_res = r.get(spec["residual"], 0.0) or 0.0
            a = _usable(r, spec, old_res)
            b = _usable(r, spec, NEW_RESIDUAL_US)
            if a is None or b is None:
                continue
            old_rederived += a
            then += b
            now += bool(r["target_usable"]) if has_stored else a
            flips += ((bool(r["target_usable"]) if has_stored else a) != b)
        out = {"input": spec_path, "input_sha256": _sha(ROOT / spec_path),
               "population": spec.get("population", "rows"),
               "rows": len(rows), "usable_now": now, "usable_rederived_at_1_184": then,
               "cells_that_flip": flips,
               "now_from": "the consumer's stored target_usable" if has_stored
                           else "re-derived from the consumer's columns (no stored verdict)",
               "rule_reproduces_stored": (old_rederived == now) if has_stored else None}
        return out
    return {"input": spec_path, "input_sha256": _sha(ROOT / spec_path),
            "population": "gate_decision calls",
            "rows": len(rows), "usable_now": now, "usable_rederived_at_1_184": then,
            "cells_that_flip": flips, "now_from": "gate_decision applied to the committed rows",
            "rule_reproduces_stored": None}


def _u5r4_rederive():
    """u5r4's analyze.py reads three row files; report each rather than one aggregate."""
    out = {}
    for name in ("measured_rows.jsonl", "measured_rows_v2.jsonl", "measured_rows_sizescale.jsonl"):
        p = ROOT / "experiments" / "gpu-sim-u5r4" / name
        if p.exists():
            spec = {"kind": "jsonl", "population": "rows", "within": "within_std_us",
                    "residual": "residual_us", "family": "family", "grid_capped": "grid_capped",
                    "compute_bound": True}
            out[name] = _rederive(str(p.relative_to(ROOT)), spec)
    return out


def _qfgy_mechanism():
    """Derive qfgy's per-population binding terms from committed rows (gpu-sim-zu6u).

    qfgy's record already fixed the sentence this inventory copied from it: "the residual does not
    bind (every session sigma here is larger)" is true only on the pair's AFTER limb.  On qfgy's
    own artifact corpus the session sigma is BELOW RESIDUAL_US, so the residual binds and the
    threshold is the constant LAUNCH_FACTOR * residual.  Recompute both populations (and the
    BEFORE limb, which has no pooled sigma) from the committed rows instead of quoting prose.
    """
    mod = _measure_module()
    factor = float(mod.LAUNCH_FACTOR)
    residual = float(mod.RESIDUAL_US)

    def _pop(rel, label, family=None):
        path = ROOT / rel
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        if family:
            rows = [r for r in rows if r.get("family") == family]
        if not rows:
            raise SystemExit("qfgy mechanism: %s has no rows" % rel)
        raw_sigmas = sorted({float(r["within_std_us"]) for r in rows if r.get("within_std_us")})
        if len(raw_sigmas) == 1:
            raw_sigma = raw_sigmas[0]
            sigma = round(raw_sigma, 6)
            binds = "residual" if residual > raw_sigma else ("sigma" if raw_sigma > residual else "equal")
            note = ("SIGMA of this population's one session; threshold = LAUNCH_FACTOR * "
                    "max(session_sigma_us, residual_us) in us")
        else:
            raw_sigma = None
            sigma = None
            binds = None
            note = ("NO POOLED SIGMA: %d distinct per-cell sigmas in this population (per-cell p95 "
                    "rows); no single session sigma exists" % len(raw_sigmas))
        thresholds = []
        for r in rows:
            within = float(r.get("within_std_us") or 0.0)
            if r.get("family") in ("gemm_naive", "matmul"):
                thr = factor * residual if residual > 0 else 0.0
            else:
                thr = factor * max(within, residual) if (within > 0 or residual > 0) else 0.0
            thresholds.append(thr)
        admitted = sum(
            1 for r, thr in zip(rows, thresholds)
            if float(r["kernel_us"]) > 0 and not r.get("grid_capped")
            and float(r["kernel_us"]) >= thr)
        out = {
            "population": label,
            "input": rel,
            "input_sha256": _sha(path),
            "rows": len(rows),
            "session_sigma_us": sigma,
            "session_sigma_unit": "us",
            "session_sigma_note": note,
            "residual_us": residual,
            "binds": binds,
            "admitted_at_live_contract": admitted,
            "of": len(rows),
        }
        if raw_sigma is not None:
            out["threshold_us"] = round(factor * max(raw_sigma, residual), 6)
        else:
            out["threshold_us"] = None
            out["threshold_us_min"] = round(min(thresholds), 6)
            out["threshold_us_median"] = round(statistics.median(thresholds), 6)
            out["threshold_us_max"] = round(max(thresholds), 6)
        return out

    pops = {
        "pair_after_limb": _pop(
            "experiments/gpu-sim-qfgy/pair_20261206_after.jsonl",
            "gpu-sim-qfgy matched-pair AFTER limb, 56 divergent_branch cells, one session "
            "(session_mad_floor), job 20261206t144146-490d27ec"),
        "artifact_corpus": _pop(
            "experiments/gpu-sim-u5r4/measured_rows_v2_sessionfloor.jsonl",
            "gpu-sim-qfgy artifact corpus, 56 divergent_branch cells, one session, "
            "job 20261202t122702-990b9d47",
            family="divergent_branch"),
        "pair_before_limb": _pop(
            "experiments/gpu-sim-qfgy/pair_20261206_before.jsonl",
            "gpu-sim-qfgy matched-pair BEFORE limb, 56 divergent_branch cells, PER-CELL p95 "
            "estimator, job 20261206t144146-490d27ec"),
    }
    after = pops["pair_after_limb"]
    corpus = pops["artifact_corpus"]
    before = pops["pair_before_limb"]
    if (after["session_sigma_us"] is None or corpus["session_sigma_us"] is None
            or after["binds"] != "sigma" or corpus["binds"] != "residual"
            or before["session_sigma_us"] is not None):
        raise SystemExit("qfgy mechanism terms moved: %r" % pops)
    statement = (
        "Derived from the terms (threshold = LAUNCH_FACTOR * max(session_sigma_us, residual_us), us): "
        "on the pair's AFTER limb sigma %.6f us > residual %.3f us, so the residual does not bind and "
        "the threshold is %.6f us (%d/%d admitted); on the artifact's own corpus sigma %.5f us is "
        "BELOW %.3f us, so THERE THE RESIDUAL BINDS, the live threshold is %.2f us = LAUNCH_FACTOR * "
        "%.3f (a constant because the residual is constant, not because the sigma is shared; %d/%d "
        "admitted either way). The pair's BEFORE limb has session_sigma_us = null (%s)."
        % (after["session_sigma_us"], residual, after["threshold_us"],
           after["admitted_at_live_contract"], after["of"],
           corpus["session_sigma_us"], residual, corpus["threshold_us"], residual,
           corpus["admitted_at_live_contract"], corpus["of"],
           before["session_sigma_note"]))
    return {
        "identity": "threshold_us = LAUNCH_FACTOR * max(session_sigma_us, residual_us)",
        "launch_factor": factor,
        "residual_us": residual,
        "populations": pops,
        "statement": statement,
    }


def build():
    consumers = []
    qfgy_mechanism = _qfgy_mechanism()
    for c in CONSUMERS:
        path = ROOT / c["path"]
        if not path.exists():
            raise SystemExit(f"consumer path does not exist: {c['path']}")
        entry = dict(c)
        if c["path"] == "experiments/gpu-sim-qfgy/gen_metrics.py":
            entry["why"] = entry["why"] + " " + qfgy_mechanism["statement"]
            entry["mechanism"] = qfgy_mechanism
        # COUNTABLE, NOT JUDGED: how many lines mention the residual quantity, and how many times the
        # lookup is actually CALLED. A file that references the module for other helpers scores 0/0
        # here, and so does an import that is never called -- both are facts a reader can check.
        text = path.read_text(errors="replace")
        entry["residual_reference_lines"] = len([ln for ln in text.splitlines()
                                                 if re.search(r"nearest_residual|RESIDUAL|residual_us", ln)])
        entry["nearest_residual_call_sites"] = text.count("nearest_residual(")
        rows_key = c.get("rows")
        if rows_key and rows_key in ROW_SOURCES:
            entry["rederived_at_1_184"] = _rederive(rows_key, ROW_SOURCES[rows_key])
        if c.get("rows") == "u5r4:all":
            entry["rederived_at_1_184"] = _u5r4_rederive()
        consumers.append(entry)
    # every file that can SEE the residual must be classified, or the scan is incomplete
    seen = {c["path"] for c in consumers}
    unclassified = []
    for path in sorted(ROOT.glob("experiments/**/*.py")) + sorted(ROOT.glob("experiments/**/*.sh")):
        rel = str(path.relative_to(ROOT))
        if rel.startswith("experiments/gpu-sim-6ofy/"):
            continue
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        if re.search(r"nearest_residual|RESIDUAL_661|RESIDUAL\s*=|gpu-sim-8zqr/measure\.py|from measure import", text):
            if rel not in seen:
                unclassified.append(rel)
    if unclassified:
        raise SystemExit(f"UNCLASSIFIED residual consumers (add them to CONSUMERS): {unclassified}")
    return {
        "what": "every file that can see the launch residual, and what RESIDUAL_US = 1.184 does to it",
        "constant_us": NEW_RESIDUAL_US,
        "constant_source": "experiments/gpu-sim-8zqr/measure.py:RESIDUAL_US",
        "pi_list_check": {
            "listed_by_pi": len(PI_LIST),
            "real_consumers_in_that_list": len([p for p in PI_LIST if p not in PI_LIST[:4]]),
            "false_positives": PI_LIST[:4],
            "why_false": "the grep substring 'import measure' also matches 'import measurement_stats' "
                         "and 'import measure_contention'; none of the four references nearest_residual "
                         "or a RESIDUAL table",
        },
        "consumers": consumers,
        "moves_now_count": sum(1 for c in consumers if c["moves_now"]),
        "regenerate": "python3 experiments/gpu-sim-6ofy/scan_consumers.py --write",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.write == a.check:
        ap.error("exactly one of --write / --check")
    fresh = json.dumps(build(), indent=2, sort_keys=True) + "\n"
    out = HERE / "consumers.json"
    if a.write:
        out.write_text(fresh)
        print(f"wrote {out}")
        return
    committed = out.read_text() if out.exists() else ""
    if committed != fresh:
        raise SystemExit(
            "consumers.json is not what the tree says: a consumer's code or rows changed. Re-run "
            "`python3 experiments/gpu-sim-6ofy/scan_consumers.py --write`, read the diff, and update "
            "FINDINGS.md if a verdict changed (gpu-sim-6ofy's CONSUMERS section exists so that a change "
            "to this constant cannot move another artifact's numbers unannounced).")
    print("consumers.json matches the tree")


if __name__ == "__main__":
    main()
