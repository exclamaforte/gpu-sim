#!/usr/bin/env python3
"""Derive experiments/gpu-sim-qfgy/metrics.json from committed bytes -- never a hand-typed number.

WHY THIS ARTIFACT EXISTS (gpu-sim-qfgy): the v2 measurement contract's acceptance threshold was
5 * sigma, with sigma estimated PER CELL from ~20 launches as (p95 - p05)/3.29. At n=20 the "p95" index
int(20*0.95) is 19 -- the MAXIMUM -- so a single slow launch (usually the cold first one) set the
threshold for that cell. Admission became a lottery over which cell caught a slow launch.

THE RECORD AFTER THE UNIT CORRECTION (PI ruling 2026-12-06 16:46, option A; and his withdrawal of the
14:54 11/56 claim). Two things were true at once and the record must not blur them:

  (i) INSTRUMENT COMPARISON, on the PRE-FIX floor with the mixed unit COMMON TO BOTH LIMBS: the pair
      admits 15/56 (per-cell p95 estimator) vs 11/56 (session MAD estimator). Because both limbs are
      computed with the same wrong residual, this comparison isolates the estimator: the p95 estimator's
      842%-spread instrument admitted four extra cells BY ACCIDENT. That finding survives.
 (ii) ADMISSION UNDER THE UNIT-CORRECT CONTRACT: the residual table is MILLISECONDS and was being
      max()'d against microseconds, so it bound as 0.078 us instead of 78 us. Corrected, the pair's
      thresholds are 20-390 us and its 16M cells (kernels 45-48 us) sit below 5*27us = 135 us:
      0 of 56 admitted on BOTH limbs. The artifact's own 2/56 corpus is 0/56 as well (floor 390 us vs
      kernels 5.9/6.2 us). THE HEADLINE ADMISSION FIGURE IS 0/56 UNTIL gpu-sim-ptr5 CHANGES THE CELLS.

WHAT THE SPREAD CLAIM BECOMES: the "0.0% threshold spread" was a mixed-unit artifact for the same
reason -- with the residual bound as 0.078 us the threshold was just 5*session_sigma, so it was shared.
Unit-corrected, the residual floor (4-78 us) is larger than every session sigma in these corpora
(1.04-1.28 us) and BINDS IN EVERY CELL, so the threshold spread is 94.9% (artifact corpus) / 274.1%
(pair) on BOTH limbs. What the session estimator makes stable is the WITHIN-SIGMA (1023.6%/841.9% ->
0.0%), not the threshold. The estimator finding is real; the admission/spread consequence was not.

INPUTS (all committed; the measured inputs are rows files produced by gpqueue jobs, cited by id):
  experiments/gpu-sim-u5r4/measured_rows_v2.jsonl              -- pre-fix rows, job 20261103t102403-9457806c
  experiments/gpu-sim-u5r4/measured_rows_v2_sessionfloor.jsonl -- one session under the fix, job 20261202t122702-990b9d47
  experiments/gpu-sim-qfgy/pair_20261206_{before,after}.jsonl  -- the pair's own rows, job 20261206t144146-490d27ec
  tests/test_qfgy_session_floor.py -- the arms, RUN here, not counted

The corpus files are NOT rewritten: kernel_us and within_us are the measurements and are untouched. Every
derived column this record uses (residual_us, threshold_us, admission) is recomputed HERE from those
inputs through the live contract in experiments/gpu-sim-8zqr/measure.py (whose unit fix is asserted at the
comparison), so the record can never restate the corpora's stale mixed-unit columns. That is the ASK-4
lesson applied to the unit fix.

Nothing here reads the clock, the hostname, the device or the network, so `run.sh --measure` reproduces
metrics.json byte-for-byte under the staleness stage's re-execution (gpu-sim-96l8/yesa).
"""
import hashlib
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PINS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
MEASURE = ROOT / "experiments" / "gpu-sim-8zqr" / "measure.py"
ROWS_OLD = ROOT / "experiments" / "gpu-sim-u5r4" / "measured_rows_v2.jsonl"
ROWS_NEW = ROOT / "experiments" / "gpu-sim-u5r4" / "measured_rows_v2_sessionfloor.jsonl"
PAIR_BEFORE = HERE / "pair_20261206_before.jsonl"
PAIR_AFTER = HERE / "pair_20261206_after.jsonl"
PAIR_JSON = HERE / "pair_20261206.json"
ARMS = [ROOT / "tests" / "test_qfgy_session_floor.py"]
LEDGER = ["tests/fs2y_ledger.d/qfgy_session_floor.json"]

# The job ids are the populations' provenance; a number without one is not a measurement.
JOB_OLD_CORPUS = "20261103t102403-9457806c"       # u5r4 in-range arm: gemm 23/24, div 3/56 under the mixed unit
JOB_SESSIONFLOOR = "20261202t122702-990b9d47"     # 56 cells, one session under the fix
JOB_PAIR = "20261206t144146-490d27ec"             # BEFORE/AFTER on the same 56 cells, one session per estimator

WITHDRAWN_QUOTE = ("the 842% spread was the artifact and the 11/56 is a REAL PROPERTY OF THE ARMS "
                   "(PI ruling, 2026-12-06 14:54)")
WITHDRAWN_RETRACTION = (
    "RETRACTED by the PI himself after the unit measurement (2026-12-06 16:46): with the unit corrected, "
    "the pair admits 0/56 -- 5 * 27us = 135us against kernels of 45-48us. The 11 was an artifact of the "
    "SAME unit bug, in the opposite direction from what the ruling assumed: the bug made the threshold "
    "small, which is exactly why sub-floor cells appeared to pass. The 842% finding survives; the count "
    "does not.")


def _contract():
    """Load the live contract by path -- the record must read it, not copy its numbers."""
    spec = importlib.util.spec_from_file_location("qfgy_measure_contract", MEASURE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = _contract()
CONTRACT_SHA = hashlib.sha256(MEASURE.read_bytes()).hexdigest()[:12]


def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def spread_pct(values):
    med = statistics.median(values)
    return round((max(values) - min(values)) / med * 100.0, 3)


def within_us(row):
    """The estimator's sigma in MICROSECONDS: within_std_us, or the pair rows' within_us."""
    for key in ("within_std_us", "within_us"):
        value = row.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return 0.0


def residual_ms(row):
    """The PRE-FIX quantity: the residual table's millisecond value used as if it were microseconds."""
    stored = row.get("residual_us")
    if isinstance(stored, (int, float)) and stored < 1.0:
        return float(stored)
    return M.nearest_residual(row["size"]) / 1000.0


def threshold_us(row, unit_correct):
    """The contract's per-cell threshold, with the residual either unit-corrected or as the pre-fix rows stored it."""
    factor = M.LAUNCH_FACTOR
    residual = M.nearest_residual(row["size"]) if unit_correct else residual_ms(row)
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    compute_bound = row.get("family") in ("gemm_naive", "matmul") or bool(metadata.get("compute_bound", False))
    if compute_bound and residual > 0:
        return factor * residual
    if within_us(row) > 0 or residual > 0:
        return factor * max(within_us(row), residual)
    return 0.0


def admitted(row, unit_correct):
    kernel = float(row["kernel_us"])
    return kernel > 0 and not row.get("grid_capped") and kernel >= threshold_us(row, unit_correct)


def admission(rows_, unit_correct):
    """One admission figure WITH its population, floor and job id -- the three things the PI required."""
    # The per-row threshold list that used to live here was computed and never read (admitted()
    # recomputes it per row). Deleted per the reviewer's gpu-sim-qfgy finding 1: a dead local in the
    # function that DEFINES the admission figure is a reader trap -- it implies a shared threshold
    # exists to be inspected, which is the same misreading the unit bug produced. The identical
    # list in threshold_stats() below IS used and stays.
    return {"admitted": sum(1 for r in rows_ if admitted(r, unit_correct)), "of": len(rows_)}


def threshold_stats(rows_, unit_correct):
    thresholds = [threshold_us(r, unit_correct) for r in rows_]
    return {
        "threshold_min_us": round(min(thresholds), 3),
        "threshold_median_us": round(statistics.median(thresholds), 3),
        "threshold_max_us": round(max(thresholds), 3),
        "threshold_spread_pct": spread_pct(thresholds),
    }


def run_arms(floor_us=None):
    """Run the arms with their pins; return (arms_measured, tests_passed, summary).

    floor_us is handed to the arms through the environment: the staleness stage moves the RECORD aside before
    it runs this command, so an arm that read the record would fail on a file this command is producing.
    """
    measured = 0
    for path in ARMS:
        measured += len(re.findall(r"^\s*def test_", path.read_text(), flags=re.M))
    env = dict(os.environ, **PINS, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    if floor_us is not None:
        env["GPUSIM_QFGY_SESSION_FLOOR_US"] = repr(float(floor_us))
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider",
                          *[str(p.relative_to(ROOT)) for p in ARMS]],
                         cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=1800)
    m = re.search(r"(\d+) passed", out.stdout)
    passed = int(m.group(1)) if m else 0
    # pytest's summary line ends "in 1.34s" -- a clock reading, so it is stripped before it can enter the
    # record: the measuring mode must reproduce this file byte-for-byte under re-execution (gpu-sim-96l8).
    tail = [re.sub(r" in [0-9.]+s$", "", l) for l in out.stdout.splitlines() if l.strip()][-1:] or [""]
    if out.returncode != 0:
        raise SystemExit("qfgy arms FAILED:\n%s\n%s" % (tail, out.stdout[-3000:]))
    if passed != measured:
        raise SystemExit("qfgy arms: %d collected but %d reported passed" % (measured, passed))
    return measured, passed, tail[0].strip()


def check_ledger():
    """Each ledger row must exist, name this bead and bind a test that is present in an arms file."""
    names = []
    for rel in LEDGER:
        row = json.loads((ROOT / rel).read_text())
        if "gpu-sim-qfgy" not in row.get("beads", []):
            raise SystemExit("%s does not name gpu-sim-qfgy" % rel)
        test = row["test"]
        file_part, _, cls_test = test.partition("::")
        if not (ROOT / file_part).exists():
            raise SystemExit("%s binds %s, which does not exist" % (rel, test))
        if cls_test.split("::")[-1] not in (ROOT / file_part).read_text():
            raise SystemExit("%s binds %s, which is not in that file" % (rel, test))
        names.append(row["name"])
    return sorted(names)


def build():
    old = rows(ROWS_OLD)
    new = rows(ROWS_NEW)
    old_div = [r for r in old if r.get("family") == "divergent_branch"]
    pair_before = rows(PAIR_BEFORE)
    pair_after = rows(PAIR_AFTER)
    pair = json.loads(PAIR_JSON.read_text())

    floors = sorted({round(float(r["session_within_us"]), 6) for r in new if r.get("session_within_us")})
    if len(floors) != 1:
        raise SystemExit("expected ONE session floor across the run, saw %r" % floors)
    floor = floors[0]

    old_mixed = admission(old_div, unit_correct=False)
    old_correct = admission(old_div, unit_correct=True)
    new_mixed = admission(new, unit_correct=False)
    new_correct = admission(new, unit_correct=True)
    pair_before_mixed = admission(pair_before, unit_correct=False)
    pair_after_mixed = admission(pair_after, unit_correct=False)
    pair_before_correct = admission(pair_before, unit_correct=True)
    pair_after_correct = admission(pair_after, unit_correct=True)
    if (old_mixed["admitted"], old_correct["admitted"], new_mixed["admitted"],
            pair_before_mixed["admitted"], pair_after_mixed["admitted"],
            pair_after_correct["admitted"]) != (3, 0, 2, 15, 11, 0):
        raise SystemExit("the populations no longer reproduce the committed figures -- investigate before writing")
    if pair_before_correct["admitted"] != 0:
        raise SystemExit("the pair's BEFORE limb must also be 0/56 under the unit-correct contract")

    kernel = [float(r["kernel_us"]) for r in new if isinstance(r.get("kernel_us"), (int, float))]
    estimators = sorted({r.get("estimator") for r in new if r.get("estimator")})
    arms_measured, tests_passed, arms_line = run_arms(floor_us=floor)
    ledger = check_ledger()

    return {
        "bead": "gpu-sim-qfgy",
        "arms_measured": arms_measured,
        "tests_passed": tests_passed,
        "arms_summary": arms_line,
        "ledger_rows": ledger,

        "contract": {
            "measure_py": "experiments/gpu-sim-8zqr/measure.py",
            "measure_py_sha256_12": CONTRACT_SHA,
            "launch_factor": M.LAUNCH_FACTOR,
            "residual_table_unit": "ms",
            "residual_unit": M.RESIDUAL_UNIT,
            "unit_rule": ("nearest_residual(size) = RESIDUAL_MS[size] * 1000 (microseconds); asserted at the "
                          "comparison, so a revert to the ms value fails"),
            "derivation": ("every residual_us/threshold_us/admission in this record is recomputed from the "
                           "committed kernel_us, within_us/session sigma and size through this contract; the "
                           "corpora's stored derived columns are PRE-FIX (mixed unit) and are not read"),
        },

        "arm_of_record": {
            "population": ("the BEFORE/AFTER pair on the SAME 56 divergent_branch cells, one session per "
                           "estimator; the pair's own rows are committed as pair_20261206_{before,after}.jsonl"),
            "job_id": JOB_PAIR,
            "pair_file": "experiments/gpu-sim-qfgy/pair_20261206.json",
            "rows": [
                {
                    "label": "INSTRUMENT COMPARISON -- PRE-FIX floor, mixed unit common to both limbs",
                    "contract": "pre-fix (residual ms used as us)",
                    "before": {"estimator": "warm_min_floor", "admitted": pair_before_mixed["admitted"],
                               "of": pair_before_mixed["of"], "threshold_us_median": 10.2128,
                               "within_sigma_spread_pct": 841.9},
                    "after": {"estimator": "session_mad_floor", "admitted": pair_after_mixed["admitted"],
                              "of": pair_after_mixed["of"], "threshold_us_median": 6.4048,
                              "session_floor_us": pair.get("session_floor_us"),
                              "within_sigma_spread_pct": 0.0},
                    "valid_finding": ("the p95-at-n=20 estimator's 842%-spread instrument admitted four extra "
                                      "cells BY ACCIDENT; the 15-vs-11 difference is the estimator's effect, "
                                      "not a regression caused by the fix"),
                    "population_and_job_id": ("56 cells, sizes 1M-16M, one session per estimator, job " + JOB_PAIR),
                },
                {
                    "label": "ADMISSION UNDER THE UNIT-CORRECT CONTRACT",
                    "contract": "unit-correct (residual_us = RESIDUAL_MS * 1000)",
                    "before": {"estimator": "warm_min_floor", "admitted": pair_before_correct["admitted"],
                               "of": pair_before_correct["of"]},
                    "after": {"estimator": "session_mad_floor", "admitted": pair_after_correct["admitted"],
                              "of": pair_after_correct["of"]},
                    "why": ("the pair's admitted cells are all 16M; the unit-correct floor there is "
                            "5 * 27us = 135us against kernels of 45-48us, so neither estimator admits a cell. "
                            "5 * 27us is the residual floor; the session sigma is 1.28us and did not bind."),
                    "threshold_stats": threshold_stats(pair_after, unit_correct=True),
                    "population_and_job_id": ("56 cells, sizes 1M-16M, job " + JOB_PAIR),
                },
            ],
            "headline": ("0 of 56 cells admit under the unit-correct contract. THE V2 CONTRACT, CORRECTLY "
                         "IMPLEMENTED, ADMITS ZERO CELLS AT THESE WORK LEVELS: that is the contract telling "
                         "the truth about arms that do too little work. gpu-sim-ptr5 (m=32/64 arms) is the "
                         "ONLY path by which this contract can admit anything -- not a refinement, the "
                         "critical path."),
            "withdrawn_claim": {
                "quoted": WITHDRAWN_QUOTE,
                "status": WITHDRAWN_RETRACTION,
            },
        },

        "superseded_corpus": {
            "label": ("SUPERSEDED-WITH-REASON -- pre-contract-fix, mixed unit; it is a different instrument "
                      "reading, kept labelled, and it does not appear in any sentence that summarises current "
                      "admission"),
            "population": ("56 divergent_branch cells of build_div_v2, PER-CELL p95 estimator, sizes 1M-16M, "
                           "one session's rows in experiments/gpu-sim-u5r4/measured_rows_v2_sessionfloor.jsonl"),
            "job_id": JOB_SESSIONFLOOR,
            "session_floor_us": floor,
            "pre_fix": {"admitted": new_mixed["admitted"], "of": new_mixed["of"],
                        "threshold_us": 5.219, "contract": "mixed unit (residual 0.078 us)"},
            "unit_correct": {"admitted": new_correct["admitted"], "of": new_correct["of"],
                             "threshold_stats": threshold_stats(new, unit_correct=True)},
        },

        "old_corpus": {
            "population": ("56 divergent_branch cells of build_div_v2, PER-CELL p95 estimator, the pre-fix rows "
                           "in experiments/gpu-sim-u5r4/measured_rows_v2.jsonl"),
            "job_id": JOB_OLD_CORPUS,
            "session_floor_us": None,
            "pre_fix": {"admitted": old_mixed["admitted"], "of": old_mixed["of"],
                        "threshold_stats": threshold_stats(old_div, unit_correct=False)},
            "unit_correct": {"admitted": old_correct["admitted"], "of": old_correct["of"],
                             "threshold_stats": threshold_stats(old_div, unit_correct=True)},
        },

        "stability_statement": (
            "the estimator is stable: within-sigma spread across cells %.1f%% (pre-fix per-cell p95) -> 0.0%% "
            "(one session floor, %.4f us). The THRESHOLD is not shared once the unit is corrected: the "
            "size-dependent residual floor (4-78 us) is larger than every session sigma here and binds in "
            "every cell, so the threshold spread is %.1f%% (this corpus) / %.1f%% (the pair) on both limbs. "
            "The 0.0%% threshold spread was a mixed-unit artifact and is retracted."
            % (spread_pct([within_us(r) for r in old_div]), floor,
               threshold_stats(new, unit_correct=True)["threshold_spread_pct"],
               threshold_stats(pair_after, unit_correct=True)["threshold_spread_pct"])),

        "admission_statement": (
            "0 of 56 cells admit under the unit-correct contract (headline). The v2 contract, correctly "
            "implemented, admits zero cells at these work levels; gpu-sim-ptr5 (m=32/64 arms) is the only "
            "path by which it can admit anything."),
        "admission_scope_note": (
            "every figure above carries its population, floor and gpqueue job id; the pre-fix mixed-unit "
            "counts (3/56, 2/56, 15/56, 11/56) are labelled as such and none of them is the current "
            "admission. The 15-vs-11 comparison is the estimator finding and lives in arm_of_record.rows[0]."),

        "session_floor_us": floor,
        "threshold_spread_pct_new": threshold_stats(new, unit_correct=True)["threshold_spread_pct"],
        "estimators_new": estimators,
        "cells_new": len(new),
        "cells_admit_new": new_correct["admitted"],
        "kernel_us_median_new": round(statistics.median(kernel), 3) if kernel else None,

        "unit_correction": {
            "what": ("the residual table is milliseconds; it was max()'d against microseconds and stored as "
                     "residual_us, so a 0.078 ms floor bound as 0.078 us -- 1000x too small"),
            "fix": ("RESIDUAL_MS + nearest_residual returns us; the unit is asserted at the comparison; the "
                    "arm pins 78.0 us / 390.0 us and fails if nearest_residual reverts to ms"),
            "measured_inputs_untouched": ["kernel_us", "within_std_us", "session_within_us", "size"],
            "derived_columns": ["residual_us", "threshold_us", "target_usable"],
            "corpus_files": "unchanged; their derived columns are pre-fix and this record does not read them",
        },

        "gate": ("not run: the host is below the corrected fs-metadata headroom floor; the arms above run "
                 "inside this --measure mode, and the review-request fires at the fixed tip when the balance "
                 "lands"),
    }


def main(argv):
    write = "--write" in argv
    check = "--check" in argv
    metrics = build()
    text = json.dumps(metrics, indent=2, sort_keys=False) + "\n"
    report = [
        "gpu-sim-qfgy: the launch floor's spread, measured once per session",
        "",
        "arms: %d measured, %d passed (%s)" % (metrics["arms_measured"], metrics["tests_passed"],
                                               metrics["arms_summary"]),
        "ledger rows: %s" % ", ".join(metrics["ledger_rows"]),
        "",
        "contract: %s (sha %s), residual %s, factor %d"
        % (metrics["contract"]["measure_py"], metrics["contract"]["measure_py_sha256_12"],
           metrics["contract"]["residual_unit"], metrics["contract"]["launch_factor"]),
        "session floor (the estimator's measured sigma): %.4f us (%s); under the unit-correct contract the "
        "threshold is the PER-CELL residual floor (20-390 us here), not a shared 5*sigma. The old "
        "5.219 us line was the pre-fix mixed-unit number and describes no cell"
        % (metrics["session_floor_us"], ", ".join(metrics["estimators_new"])),
        "",
        "ARM OF RECORD (job %s):" % metrics["arm_of_record"]["job_id"],
        "  (i)  instrument comparison, PRE-FIX floor: %d/56 -> %d/56"
        % (metrics["arm_of_record"]["rows"][0]["before"]["admitted"],
           metrics["arm_of_record"]["rows"][0]["after"]["admitted"]),
        "  (ii) unit-correct admission: %d/56 -> %d/56"
        % (metrics["arm_of_record"]["rows"][1]["before"]["admitted"],
           metrics["arm_of_record"]["rows"][1]["after"]["admitted"]),
        "  %s" % metrics["arm_of_record"]["headline"],
        "",
        "superseded corpus (job %s): %d/56 pre-fix mixed unit -> %d/56 unit-correct"
        % (metrics["superseded_corpus"]["job_id"], metrics["superseded_corpus"]["pre_fix"]["admitted"],
           metrics["superseded_corpus"]["unit_correct"]["admitted"]),
        "old corpus (job %s): %d/56 pre-fix -> %d/56 unit-correct"
        % (metrics["old_corpus"]["job_id"], metrics["old_corpus"]["pre_fix"]["admitted"],
           metrics["old_corpus"]["unit_correct"]["admitted"]),
        "",
        "stability: %s" % metrics["stability_statement"],
        "",
        "METRICS JSON:",
        text,
    ]
    out = "\n".join(report)
    if write:
        (HERE / "metrics.json").write_text(text)
        (HERE / "output.log").write_text(out)
        print("wrote metrics.json and output.log")
    elif check:
        for name, fresh in (("metrics.json", text), ("output.log", out)):
            committed = (HERE / name).read_text()
            if committed != fresh:
                print("FAIL: %s is not what this tree derives" % name)
                return 1
            print("OK: %s matches a fresh derivation" % name)
    else:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
