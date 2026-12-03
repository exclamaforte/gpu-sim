#!/usr/bin/env python3
"""gpu-sim-21no: derive the record from the two device sweeps -- every number computed from committed rows.

WHAT THIS RECORD DOES, and what it deliberately does not: it measures what each knob does to the marginal work
and where the 40 us target falls on the measured curve. It does NOT pick a multiplier: the A/B decision and the
56-cell re-run belong to the follow-up bead, so nothing here claims an admission count or names an m.

WHAT THE TWO SWEEPS SAY, and this record derives both:

  repeats (rows.jsonl, job 20261202t144221-268ee7cf): the SAME dispatch repeated m times inside one timed
  region and divided by m. The derived marginal work does NOT grow -- it stays at the noise level of a
  sub-microsecond kernel while the timed region itself grows by m. Repetition amortizes per-REGION overhead,
  which is not what these cells are limited by, so that half of option B cannot move a cell out of the noise.

  passes (rows_inner.jsonl, job 20261202t144348-5d8675d2): each dispatch makes K passes over the whole
  buffer, grid/block unchanged. Marginal work grows LINEARLY in K, and the small cell reaches the reviewer's
  ~40 us target at a pass count this record names. R=8 at the same K reproduces the R=1 value, which is the
  independence check that says the lever is K and not the region length.

INPUTS are the two committed rows files, plus the 1.4826 * MAD contract constant -- and WHERE that factor comes
from is CONDITIONAL on the tree, recorded as estimator.source and asserted by an arm:

  * if experiments/gpu-sim-8zqr/measure.py defines robust_sigma_us, the record CALLS it and says so
    ("called: experiments/gpu-sim-8zqr/measure.py:robust_sigma_us");
  * if it does not (the state of this tree at this commit: that function does not exist here), the record uses
    the typed 1.4826 contract constant and says exactly that, naming the function as ABSENT rather than called.

Either way the provenance is COMPUTED at derivation time, never typed into the record, and a test fails if the
tree defines the estimator while the record still claims the constant. The factor is not typed into the record in
either state: it is CALLED from the tree's robust_sigma_us when that function exists, and otherwise it is the
typed 1.4826 contract constant, labelled as such. qfgy's warm-discard needs >= 10 raw trials; this sweep's
sample is 7 already-medianed cells, so the discard does not apply in either state. Outputs: metrics.json
(CPU-derived, byte-reproducible) and output.log (the same numbers, readable). No clock, no host fact, no device.
"""
import json
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPEATS = HERE / "rows.jsonl"
PASSES = HERE / "rows_inner.jsonl"
TARGET_US = 40.0          # the reviewer's "clears ~5-10x the floor (>40 us)" from the bead's option B
THRESHOLD_MULT = 5.0      # the v2 contract's multiplier, unchanged (gpu-sim-qfgy)


def rows(path):
    if not path.exists():
        raise SystemExit("%s is missing" % path)
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


CONTRACT_FACTOR = 1.4826   # the typed contract constant: 1.4826 * MAD == sigma for a normal sample
MEASURE_PATH = ROOT / "experiments" / "gpu-sim-8zqr" / "measure.py"


def qfgy_estimator(measure_path=None):
    """(factor, provenance): the MAD->sigma factor and a COMPUTED statement of where it came from.

    PI RULING (2026-12-02, item 5.f): the session-floor estimator must be IMPORTED from the qfgy module, not
    re-implemented -- one rule, one implementation. The reviewer's 2026-12-03 verdict (REQUIRED 2) adds the
    conditional truth: a commit that does not carry experiments/gpu-sim-8zqr/measure.py:robust_sigma_us must say
    so, because the record used to name that function and claim it was called, which is invented provenance. Two
    states, and the record can only be in one of them:

      * the function IS in this tree  -> it is CALLED, on a sample whose MAD is known (kept sample [1..7] ms:
        median 4, MAD 2 ms; that function returns microseconds, hence /2000 for the dimensionless factor), and
        the provenance says so;
      * it is ABSENT                  -> the typed contract constant is used, and the provenance says THAT, in
        words, including that the qfgy estimator is not in the tree at this commit.

    The path is overridable so an arm can drive BOTH states with stub modules instead of asserting that a
    literal equals itself.
    """
    # NO ENVIRONMENT INPUT: an env var that silently changes the recorded factor/provenance
    # would make the record depend on the caller (reviewer verdict 2026-12-03). Callers pass a path.
    path = Path(measure_path) if measure_path else Path(MEASURE_PATH)
    # A RECORD MAY NOT CARRY A PRUNABLE PATH: under a worktree the absolute module path contains .lab/wt, and a
    # record must outlive the tree it was taken in (the pre-submit refuses it, correctly). The provenance keeps
    # the part that is a function of the CODE -- the repo-relative module and the state -- and drops where this
    # checkout happens to live.
    shown = os.path.relpath(str(path), str(ROOT)) if str(path).startswith(str(ROOT)) else str(path)
    fn = None
    if path.is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location("qfgy_measure_contract", str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, "robust_sigma_us", None)
    if fn is None:
        return (CONTRACT_FACTOR,
                "contract-constant: the typed 1.4826 * MAD contract constant, NOT the gpu-sim-qfgy estimator "
                "-- that function does not exist in this tree at this commit (%s has no robust_sigma_us)"
                % shown)
    return (round(fn([99.0] * 5 + [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]) / 2000.0, 6),
            "called: %s:robust_sigma_us -- the function is present in this tree and was CALLED to obtain the "
            "factor" % shown)


MAD_FACTOR, ESTIMATOR_PROVENANCE = qfgy_estimator()


def mad_sigma_us(values):
    """Session-level sigma of the EMPTY measurements in this run: MAD_FACTOR * MAD.

    MAD_FACTOR comes from qfgy_estimator(), which CALLS experiments/gpu-sim-8zqr/measure.py:robust_sigma_us when
    this tree carries it and otherwise returns the typed 1.4826 contract constant, labelled as such. The sigma
    below is computed from whichever factor applies; the factor itself is called, or is the typed contract
    constant, and is never typed into the record (see the module docstring and the estimator arm). Inputs are ALREADY in
    microseconds -- an extra factor of 1000 here silently turned a 0.6 us sigma into 521 us and made the
    threshold absurd (caught by the search refusing the whole sweep).
    """
    m = statistics.median(values)
    return round(MAD_FACTOR * statistics.median([abs(v - m) for v in values]), 4)


def slope(xs, ys):
    """Least-squares slope of y on x -- work added per unit of the multiplier."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    return round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den, 4) if den else 0.0


def build():
    rep = rows(REPEATS)
    pas = rows(PASSES)

    # --- sweep 1: repeats. Flatness is the claim: kernel_us at the largest m must not exceed the value at m=1
    # by more than the noise this run's own empty medians show.
    rep_summary = {}
    for cell in sorted({r["cell"] for r in rep}):
        vals = sorted((r["m"], r["kernel_us"]) for r in rep if r["cell"] == cell)
        rep_summary[cell] = {
            "kernel_us_at_m1": vals[0][1],
            "kernel_us_at_max_m": vals[-1][1],
            "max_m": vals[-1][0],
            "ratio_max_over_m1": round(vals[-1][1] / vals[0][1], 3) if vals[0][1] else None,
            "region_ms_at_m1": next(r["scale_ms"] for r in rep if r["cell"] == cell and r["m"] == 1),
            "region_ms_at_max_m": next(r["scale_ms"] for r in rep if r["cell"] == cell
                                       and r["m"] == vals[-1][0]),
        }
    rep_flat = all(v["ratio_max_over_m1"] is not None and v["ratio_max_over_m1"] < 2.0
                   for v in rep_summary.values())

    # --- sweep 2: passes. Threshold from THIS run's empty medians (session-level, MAD).
    # the floor's jitter is per GRID (an empty launch of 4096 blocks costs ~4 us, of 65536 blocks ~33 us), so
    # the session sigma is taken over the SMALL cell's own empty medians -- the cell the multiplier is for.
    small_empties = [r["empty_ms"] * 1000.0 for r in pas
                     if r["cell"] == "small" and r["dispatches"] == 1]
    sigma_us = mad_sigma_us(small_empties)
    threshold_us = round(THRESHOLD_MULT * sigma_us, 3)
    small = sorted((r["passes"], r["kernel_us"]) for r in pas if r["cell"] == "small"
                   and r["dispatches"] == 1)
    large = sorted((r["passes"], r["kernel_us"]) for r in pas if r["cell"] == "large"
                   and r["dispatches"] == 1)
    # the smallest pass count that clears BOTH the reviewer's target and 5x the measured floor with margin --
    # a FACT about the sweep, not a recommendation: this record names where the curve crosses, and the
    # follow-up bead (with the PI's own acceptance) is where a multiplier is chosen and re-run.
    need = max(TARGET_US, threshold_us)
    first = next((k for k, us in small if us >= need), None)
    if first is None:
        raise SystemExit("no measured pass count clears %.1f us for the small cell" % need)
    below = [k for k, us in small if k < first]
    k_below = below[-1] if below else None

    # THE LINEAR FIT, over the range where linearity is actually visible. K=1/2/4 sit inside the floor's own
    # jitter (1.76 / 0.32 / 2.27 us, non-monotone); including them drags an intercept the pass growth does
    # not have, so the fit -- and the crossing derived from it -- uses K >= 8 and REPORTS the residuals, so
    # "linear" is a measured statement with a number attached rather than a word.
    FIT_MIN_K = 8
    fit_pts = [(k, us) for k, us in small if k >= FIT_MIN_K]
    xs = [k for k, _ in fit_pts]
    ys = [us for _, us in fit_pts]
    us_per_pass = slope(xs, ys)
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    intercept = round(my - us_per_pass * mx, 4)
    residuals = [round(us - (intercept + us_per_pass * k), 4) for k, us in fit_pts]
    k_cross = round((need - intercept) / us_per_pass, 1) if us_per_pass else None
    k_cross_through_origin = round(need / us_per_pass, 1) if us_per_pass else None
    # independence of the region length: the same K with 8 dispatches per region must agree
    indep = next((r for r in pas if r["cell"] == "small" and r["dispatches"] != 1), None)
    indep_k = indep["passes"] if indep else None
    indep_us = indep["kernel_us"] if indep else None
    indep_ref = dict(small).get(indep_k) if indep_k is not None else None
    indep_ok = (indep_ref is not None and indep_us is not None
                and abs(indep_us - indep_ref) / indep_ref <= 0.05)

    return {
        "bead": "gpu-sim-21no",
        "question": ("what does each knob do to a v2 cell's marginal work, and where does the 40 us target "
                     "fall on the measured curve? This record measures; it does not choose a multiplier"),
        "repeats_sweep": {
            "claim": "repeating the SAME dispatch inside one timed region does not raise the marginal work",
            "per_cell": rep_summary,
            "flat_within_2x": rep_flat,
        },
        "passes_sweep": {
            "claim": ("beyond the floor's jitter (passes >= %d) the marginal work grows linearly, which is "
                      "why a pass count is the knob with range" % FIT_MIN_K),
            "small": [{"passes": k, "kernel_us": us} for k, us in small],
            "large": [{"passes": k, "kernel_us": us} for k, us in large],
            "linear_fit": {
                "range": "passes >= %d (the three points inside the floor noise are excluded and shown above)"
                         % FIT_MIN_K,
                "points": [{"passes": k, "kernel_us": us, "residual_us": r}
                           for (k, us), r in zip(fit_pts, residuals)],
                "us_per_pass_small": us_per_pass,
                "intercept_us": intercept,
                "max_abs_residual_us": max(abs(r) for r in residuals),
                "us_per_pass_large_all_points": slope([k for k, _ in large], [us for _, us in large]),
            },
        },
        "threshold_us": threshold_us,
        "threshold_basis": ("5 x %s * MAD of THIS run's %d small-cell single-dispatch empty medians (the "
                            "sample the sigma is computed over), the same estimator and multiplier "
                            "gpu-sim-qfgy established" % (MAD_FACTOR, len(small_empties))),
        "sigma_us": sigma_us,
        "estimator": {
            # COMPUTED, never a claim: which of the two states this tree is in, and the factor that was used
            "source": ESTIMATOR_PROVENANCE,
            "factor": MAD_FACTOR,
            "formula": "%s * median(|x - median(x)|)" % MAD_FACTOR,
            "warm_discard_applies": False,
            "why": ("qfgy discards 5 cold launches from RAW trials (>= 10 needed); this sample is 7 cells that "
                    "are already medians, so the discard has nothing to remove and the factor is the part that "
                    "transfers"),
        },
        "target_us": TARGET_US,
        "first_measured_point_over_target": {"passes": first, "kernel_us": dict(small)[first],
                                             "over_threshold": round(dict(small)[first] / threshold_us, 2)},
        "last_measured_point_under_target": {"passes": k_below, "kernel_us": dict(small).get(k_below)},
        "crossing": {
            "needs_us": need,
            "least_squares_line_k": k_cross,
            "through_origin_k": k_cross_through_origin,
            "note": ("the line's crossing is the reported interpolation; target/slope (through the origin) is "
                     "reported separately and is NOT the least-squares crossing"),
        },
        "independence_of_region_length": {
            "passes": indep_k, "dispatches": indep["dispatches"] if indep else None,
            "kernel_us": indep_us, "kernel_us_at_one_dispatch": indep_ref, "within_5pct": indep_ok,
        },
        "measurement_note": (
            "Passes over the buffer raise the marginal work; repeating the dispatch does not (flat within %s). "
            "The %.1f us target is crossed between %s passes (%.3f us) and %d passes (%.3f us) on the measured "
            "grid; the least-squares line over passes >= %d crosses at %.1f passes (max residual %.3f us), and "
            "target/slope through the origin gives %.1f. THIS RECORD DOES NOT SELECT A MULTIPLIER: the A/B "
            "decision and the 56-cell re-run are a separate, PI-scoped bead, and no admission count is claimed "
            "here."
            % ("2x" if rep_flat else "MORE than 2x", need, k_below, dict(small).get(k_below, 0.0), first,
               dict(small)[first], FIT_MIN_K, k_cross or 0.0, max(abs(r) for r in residuals),
               k_cross_through_origin or 0.0)),
        # the same derive-at-read-time RULE the other CPU-only artifacts carry, INCLUDING the declaration
        # the citation checker requires: without the "UNVERIFIABLE FOR THIS TIP by design" half the checker
        # read the field as a claim with no tip hash (measured: the gate's unit-suite delta caught it).
        "gate": ("scripts/gate.sh --fast runs in the pre-submit at the tip being submitted; this record "
                 "commits the RULE, not the result. Derive it at read time: the newest GATE OK record under "
                 ".lab/gate-logs whose tip is an ancestor of HEAD (records are directories "
                 ".lab/gate-logs/<tip8>-<timestamp>/), with drift measured by 'git diff --name-only "
                 "<tip8>..HEAD'. UNVERIFIABLE FOR THIS TIP by design: handle none; delta derived at read "
                 "time, not committed -- a copied derived value goes stale by construction."),
    }


def main(argv):
    write = "--write" in argv
    doc = build()
    text = json.dumps(doc, indent=2) + "\n"
    log = [
        "gpu-sim-21no: what each knob does to a v2 cell's marginal work, and where the 40 us target falls",
        "",
        "repeats sweep (rows.jsonl): marginal work does not grow with the repetition count",
    ]
    for cell, v in doc["repeats_sweep"]["per_cell"].items():
        log.append("  %-5s m=1 %.3f us -> m=%d %.3f us (x%s); region %.4f -> %.4f ms"
                   % (cell, v["kernel_us_at_m1"], v["max_m"], v["kernel_us_at_max_m"],
                      v["ratio_max_over_m1"], v["region_ms_at_m1"], v["region_ms_at_max_m"]))
    log += ["", "passes sweep (rows_inner.jsonl): %.4f us per pass (small, passes >= 8), %.4f (large, all "
            "points)" % (doc["passes_sweep"]["linear_fit"]["us_per_pass_small"],
                         doc["passes_sweep"]["linear_fit"]["us_per_pass_large_all_points"])]
    for r in doc["passes_sweep"]["small"]:
        log.append("  small K=%-3d %8.3f us" % (r["passes"], r["kernel_us"]))
    log += ["", "threshold %.3f us (5 x session sigma %.4f us); target %.1f us" %
            (doc["threshold_us"], doc["sigma_us"], doc["target_us"]),
            "fit over passes >= %s: %.4f us/pass, intercept %.4f us, max residual %.4f us; crossing %.1f "
            "(target/slope through the origin: %.1f)"
            % (doc["passes_sweep"]["linear_fit"]["range"].split()[2],
               doc["passes_sweep"]["linear_fit"]["us_per_pass_small"],
               doc["passes_sweep"]["linear_fit"]["intercept_us"],
               doc["passes_sweep"]["linear_fit"]["max_abs_residual_us"],
               doc["crossing"]["least_squares_line_k"], doc["crossing"]["through_origin_k"]),
            "first measured point over the target: %d passes -> %.3f us (%.2fx threshold); last under: %s "
            "passes -> %.3f us"
            % (doc["first_measured_point_over_target"]["passes"],
               doc["first_measured_point_over_target"]["kernel_us"],
               doc["first_measured_point_over_target"]["over_threshold"],
               doc["last_measured_point_under_target"]["passes"],
               doc["last_measured_point_under_target"]["kernel_us"] or 0.0),
            "region-length independence: K=%s with %s dispatches -> %.3f us vs %.3f at one dispatch (%s)"
            % (doc["independence_of_region_length"]["passes"],
               doc["independence_of_region_length"]["dispatches"],
               doc["independence_of_region_length"]["kernel_us"] or 0.0,
               doc["independence_of_region_length"]["kernel_us_at_one_dispatch"] or 0.0,
               "within 5%" if doc["independence_of_region_length"]["within_5pct"] else "MISMATCH"),
            "", "MEASUREMENT: " + doc["measurement_note"], "", "METRICS JSON:", text]
    out = "\n".join(log)
    if write:
        (HERE / "metrics.json").write_text(text)
        (HERE / "output.log").write_text(out)
        print("wrote metrics.json and output.log")
    else:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
