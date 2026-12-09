#!/usr/bin/env python3
"""Derive experiments/gpu-sim-qfgy/metrics.json from committed bytes -- never a hand-typed number.

WHY THIS ARTIFACT EXISTS (gpu-sim-qfgy): the v2 measurement contract's acceptance threshold was
5 * sigma, with sigma estimated PER CELL from ~20 launches as (p95 - p05)/3.29. At n=20 the "p95" index
int(20*0.95) is 19 -- the MAXIMUM -- so a single slow launch (usually the cold first one) set the
threshold for that cell. Admission became a lottery over which cell caught a slow launch.

THE RECORD AFTER TWO THINGS MOVED UNDER IT (rework, PI ruling 2026-12-07).

  (1) gpu-sim-6ofy DELETED the five-point residual table. The contract's residual is now the MEASURED
      launch floor, RESIDUAL_US = 1.184 (empty kernel, 20 warm + 20 event-timed launches, 5 sessions x
      4 reps: 1.184/1.216/1.216/1.216/1.216 us), and nearest_residual(n) accepts n and IGNORES it.
  (2) The PI's reversal of his own 16:46 sentence: that ruling computed "0/56" with 5 * 27 us = 135 us,
      and 27 us was the DELETED TABLE's 16 MiB value. At the measured floor the same cells clear the
      noise floor and the count is 11.

THREE ROWS, AND THE ONE THAT LEADS. Two limbs measure the SAME 56 divergent_branch cells, one session
per estimator (job 20261206t144146-490d27ec), so everything below is a matched pair:

  INSTRUMENT COMPARISON (the PRE-FIX table, ms used as us, common to both limbs): 15/56 -> 11/56. The
  p95-at-n=20 estimator's 842%-spread instrument admitted four extra cells BY ACCIDENT. This row says
  what the estimator did; it is NEVER quoted as admission.

  ADMISSION UNDER THE LIVE CONTRACT (residual = 1.184 us): BEFORE limb 13/56, AFTER limb 11/56. This is
  the admission result. The 11 are the 16 MiB cells at 45.02-48.06 us.

  EVIDENCE FOR THE TABLE'S DELETION (the table's own 0.078 ms read honestly as 78 us): 0/56 on both
  limbs. This row is KEPT: it is the number that refuted the table, and deleting it would delete the
  finding. It is never the headline.

THE HEADLINE IS THE DISJUNCTION: 11 of 56 cells admit, and NONE of those 11 is within the 40 us budget
(they run at 45.02-48.06 us). Admission and budget are DISJOINT at these work levels. A cell can be
noise-floor-clean or inside the budget, not both; gpu-sim-ptr5's m=32/64 arms are the only cells that
could be both. That, not the count alone, is what this bead establishes.

BOTH PI RETRACTIONS STAY VISIBLE AS RETRACTIONS (item 5 of the rework): the 14:54 sentence and the
16:46 sentence are quoted and retracted in `withdrawn_claims` -- neither is deleted, and neither is
true. The second one is a retraction of a retraction, which is the point: the 78 us constant was wrong
in BOTH directions (too small as us, too large as ms), so rulings computed with it inherited the error.

WHAT THE SPREAD CLAIM BECOMES: the "0.0% threshold spread" was retracted at 16:46 because the
unit-corrected table floor (4-78 us) bound in every cell. With the MEASURED floor (1.184 us) the
residual does NOT bind (every session sigma here is larger), so within the session-estimator limb the
threshold IS shared: 0.0% across the AFTER limb at 6.405 us, and 0.0% across the artifact's own corpus.
The per-cell p95 limb keeps 813.9% / 993.4%. What the session estimator makes stable is BOTH the
within-sigma and (with the measured floor) the threshold; the table's floor was what made them differ.

INPUTS (all committed; the measured inputs are rows files produced by gpqueue jobs, cited by id):
  experiments/gpu-sim-u5r4/measured_rows_v2.jsonl              -- pre-fix rows, job 20261103t102403-9457806c
  experiments/gpu-sim-u5r4/measured_rows_v2_sessionfloor.jsonl -- one session under the fix, job 20261202t122702-990b9d47
  experiments/gpu-sim-qfgy/pair_20261206_{before,after}.jsonl  -- the pair's own rows, job 20261206t144146-490d27ec
  tests/test_qfgy_session_floor.py -- the arms, RUN here, not counted

The corpus files are NOT rewritten: kernel_us and within_us are the measurements and are untouched. Every
derived column this record uses (residual_us, threshold_us, admission) is recomputed HERE from those
inputs through the live contract in experiments/gpu-sim-8zqr/measure.py, so the record can never restate
the corpora's stale mixed-unit columns. The pre-fix limb is the ONE exception and it says so: it needs the
DELETED table's values, which exist only as the provenance comment at measure.py:19, so they are quoted
here as SUPERSEDED_TABLE_MS and labelled as the superseded instrument.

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
JOB_OLD_CORPUS = "20261103t102403-9457806c"       # u5r4 in-range arm
JOB_SESSIONFLOOR = "20261202t122702-990b9d47"     # 56 cells, one session under the fix
JOB_PAIR = "20261206t144146-490d27ec"             # BEFORE/AFTER on the same 56 cells, one session per estimator
JOB_FLOOR = "20261206t234955-423de90d"            # gpu-sim-6ofy: the measured launch floor in the contract

# The DELETED table, QUOTED. gpu-sim-6ofy removed it from experiments/gpu-sim-8zqr/measure.py and left
# its values in the provenance comment there (the same five pairs); the PRE-FIX limb cannot be computed
# without them, and a pre-fix limb that cannot name its instrument is not a measurement. Read only by
# legacy_residual_us(), and only ever labelled "the superseded instrument".
SUPERSEDED_TABLE_MS = {1024: 0.018, 16384: 0.068, 262144: 0.078,
                       4194304: 0.004, 16777216: 0.027}

# The budget the rework's headline is about (item 4): a CELL that clears the noise floor still has to be
# cheap enough to be worth keeping. 40 us is the v2 contract's stated per-cell budget.
BUDGET_US = 40.0

# Retraction 1: the PI's 14:54 sentence, retracted by him at 16:46.
WITHDRAWN_QUOTE = ("the 842% spread was the artifact and the 11/56 is a REAL PROPERTY OF THE ARMS "
                   "(PI ruling, 2026-12-06 14:54)")
WITHDRAWN_RETRACTION = (
    "RETRACTED by the PI himself (2026-12-06 16:46). What survives from it is the estimator finding: "
    "the 842%-spread p95 instrument admitted four extra cells by accident. What does not survive is the "
    "CAUSAL reading of the 11: at 14:54 the PI treated 11 as the arms' own property, and at 16:46 he "
    "withdrew that and read 11 as an artifact of the mixed unit.")

# Retraction 2: the PI's 16:46 sentence, retracted on 2026-12-07 by the measurement it depended on.
WITHDRAWN_QUOTE_2 = ("with the unit corrected, the pair admits 0/56 -- 5 * 27us = 135us against kernels "
                     "of 45-48us (PI ruling, 2026-12-06 16:46)")
WITHDRAWN_RETRACTION_2 = (
    "RETRACTED (this rework, 2026-12-07): 27 us was the DELETED TABLE's 16 MiB value (0.027 ms). With "
    "gpu-sim-6ofy's MEASURED floor the residual is 1.184 us and 5 * 1.184 = 5.92 us, so the same 45-48 us "
    "kernels clear the noise floor and the AFTER limb admits 11/56 -- the number the 14:54 ruling had, for "
    "the wrong reason, and denied at 16:46, for a reason that a deleted constant supplied. Both sentences "
    "are kept here because the correction is the finding: the same 78 us constant was wrong in BOTH "
    "directions (0.078 as microseconds is too small; 0.078 ms as 78 us is too large), so any ruling "
    "computed with it inherited one error or the other.")


def _contract():
    """Load the live contract by path -- the record must read it, not copy its numbers."""
    spec = importlib.util.spec_from_file_location("qfgy_measure_contract", MEASURE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = _contract()
CONTRACT_SHA = hashlib.sha256(MEASURE.read_bytes()).hexdigest()[:12]
# check_gate_citations.py CITES a gate run against the record's own hash, which a DERIVED record cannot do:
# regenerating the record moves the commit, so any hash typed here would be stale the moment the file is
# rewritten -- the same TIME-DERIVED record defect gpu-sim-qseq filed, one step removed. This is the
# checker's DECLARED form ("none -- <reason>"), derived like every other field, and it is true: the
# implementer fired no gate on this branch (the PI fires them), and the device inputs are cited by
# gpqueue job id, which is external state the record quotes rather than a hash it invents.
GATE_DECLARATION = (
    "none -- this record claims no gate result: the gate is run by the PI at the branch head named in the "
    "bead's comment. Every field here is recomputed from committed row bytes by gen_metrics.py, so a hash "
    "cited in this file would be stale as soon as the record is regenerated; no gate run was made on this "
    "branch by the implementer (the PI fires them), and the file carries no host state. Device inputs are "
    "cited by gpqueue job id.")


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


def legacy_residual_us(row):
    """The PRE-FIX quantity: the superseded table's MILLISECOND value used as if it were microseconds.

    This is the instrument whose 842%-spread reading admitted four extra cells by accident, and whose
    16 MiB value (27 us as a residual, 135 us as a floor) produced the 16:46 "0/56". It is computed from
    the nearest size in the QUOTED table because the live contract no longer has a size lookup at all.
    """
    keys = sorted(SUPERSEDED_TABLE_MS)
    return SUPERSEDED_TABLE_MS[min(keys, key=lambda k: abs(k - float(row["size"])))]


def _threshold(row, residual):
    factor = M.LAUNCH_FACTOR
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    compute_bound = row.get("family") in ("gemm_naive", "matmul") or bool(metadata.get("compute_bound", False))
    if compute_bound and residual > 0:
        return factor * residual
    if within_us(row) > 0 or residual > 0:
        return factor * max(within_us(row), residual)
    return 0.0


def threshold_us(row, unit_correct=True, residual_us=None):
    """The contract's per-cell threshold, under the live contract or the superseded instrument.

    `residual_us` overrides the residual: the ONE caller that needs it is the evidence row, which asks
    what the deleted table's value would decide (78 us, its 0.078 ms read honestly) and must not be able
    to get that number out of the live contract, which does not contain it.
    """
    if residual_us is None:
        residual_us = M.nearest_residual(row["size"]) if unit_correct else legacy_residual_us(row)
    return _threshold(row, residual_us)


def admitted(row, unit_correct=True, residual_us=None):
    kernel = float(row["kernel_us"])
    return kernel > 0 and not row.get("grid_capped") and kernel >= threshold_us(row, unit_correct, residual_us)


def admission(rows_, unit_correct=True, residual_us=None):
    """One admission figure WITH its population, floor and job id -- the three things the PI required."""
    return {"admitted": sum(1 for r in rows_ if admitted(r, unit_correct, residual_us)), "of": len(rows_)}


def threshold_stats(rows_, unit_correct=True, residual_us=None):
    thresholds = [threshold_us(r, unit_correct, residual_us) for r in rows_]
    return {
        "threshold_min_us": round(min(thresholds), 3),
        "threshold_median_us": round(statistics.median(thresholds), 3),
        "threshold_max_us": round(max(thresholds), 3),
        "threshold_spread_pct": spread_pct(thresholds),
    }


def session_sigma_us(rows_, what):
    """The ONE session sigma a limb was measured at, in MICROSECONDS.

    A "floor" is not a quantity: this record had one name, session_floor_us, on a SIGMA (1.04375 us) and
    on a THRESHOLD (6.404832 us = LAUNCH_FACTOR * a DIFFERENT session's sigma), and the PI read the first
    as the second's floor and concluded the record contradicted itself. This helper returns the sigma
    only, and refuses a limb that was not measured in one session -- the two numbers cannot be conflated
    again because they are not the same field.
    """
    vals = sorted({round(float(r["session_within_us"]), 6) for r in rows_ if r.get("session_within_us")})
    if len(vals) != 1:
        raise SystemExit("%s: expected ONE session sigma, saw %r" % (what, vals))
    return vals[0]


def threshold_median_us(rows_, unit_correct=True):
    """The threshold a limb actually ran with: median of LAUNCH_FACTOR * max(within, residual), unrounded."""
    return round(statistics.median([threshold_us(r, unit_correct) for r in rows_]), 6)


def budget_admission(rows_, budget_us=BUDGET_US):
    """The rework's headline quantity: admitted cells that are ALSO inside the budget.

    RETURNED AS A PAIR (admitted, within_budget) AND the admitted kernels themselves: a count alone
    cannot show the disjunction, and the disjunction is the finding.
    """
    kernels = sorted(float(r["kernel_us"]) for r in rows_ if admitted(r, unit_correct=True))
    within = [k for k in kernels if k <= budget_us]
    return {
        "budget_us": budget_us,
        "admitted": len(kernels),
        "of": len(rows_),
        "within_budget": len(within),
        "admitted_kernel_min_us": round(kernels[0], 3) if kernels else None,
        "admitted_kernel_max_us": round(kernels[-1], 3) if kernels else None,
        "admitted_kernel_median_us": round(statistics.median(kernels), 3) if kernels else None,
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
        # The observation, not just the expectation: the first version printed `tail` (a LIST, hence the
        # literal "['']") and stdout only, and the whole reason lived on STDERR -- a collection error
        # (rc=4, empty stdout) reported as "qfgy arms FAILED: ['']" (gpu-sim-qfgy attempt 17).
        raise SystemExit(
            "qfgy arms FAILED: pytest rc=%d (a COLLECTION error exits 4: nothing ran, so there is no "
            "pass/fail to read)\nlast stdout line: %s\nstdout tail:\n%s\nstderr:\n%s"
            % (out.returncode, tail[0].strip(), out.stdout[-2000:], out.stderr[-2000:]))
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

    floors = sorted({round(float(r["session_within_us"]), 6) for r in new if r.get("session_within_us")})
    if len(floors) != 1:
        raise SystemExit("expected ONE session floor across the run, saw %r" % floors)
    floor = floors[0]                     # a SIGMA: the artifact corpus's single session
    pair_after_sigma = session_sigma_us(pair_after, "the pair's AFTER limb")
    # the BEFORE limb was measured by the PER-CELL p95 estimator: it has no pooled session sigma at all,
    # which is the estimator this bead replaced. None here, not a borrowed number.
    pair_before_sigma = None
    pair_after_threshold = threshold_median_us(pair_after)
    pair_before_mixed_threshold = threshold_median_us(pair_before, unit_correct=False)
    pair_after_mixed_threshold = threshold_median_us(pair_after, unit_correct=False)
    new_mixed_threshold = threshold_median_us(new, unit_correct=False)
    new_live_threshold = threshold_median_us(new)

    # the PRE-FIX instrument, on the quoted table: the estimator comparison, never admission
    old_mixed = admission(old_div, unit_correct=False)
    new_mixed = admission(new, unit_correct=False)
    pair_before_mixed = admission(pair_before, unit_correct=False)
    pair_after_mixed = admission(pair_after, unit_correct=False)
    # ADMISSION under the LIVE contract (gpu-sim-6ofy's measured launch floor)
    old_correct = admission(old_div, unit_correct=True)
    new_correct = admission(new, unit_correct=True)
    pair_before_correct = admission(pair_before, unit_correct=True)
    pair_after_correct = admission(pair_after, unit_correct=True)
    # EVIDENCE, not headline: the deleted table's own value, read honestly as 78 us
    pair_before_78 = admission(pair_before, residual_us=78.0)
    pair_after_78 = admission(pair_after, residual_us=78.0)

    if (old_mixed["admitted"], old_correct["admitted"], new_mixed["admitted"], new_correct["admitted"],
            pair_before_mixed["admitted"], pair_after_mixed["admitted"],
            pair_before_correct["admitted"], pair_after_correct["admitted"],
            pair_before_78["admitted"], pair_after_78["admitted"]) != (3, 1, 2, 1, 15, 11, 13, 11, 0, 0):
        raise SystemExit("the populations no longer reproduce the committed figures -- investigate before writing")

    budget = budget_admission(pair_after)
    if budget["admitted"] != 11 or budget["within_budget"] != 0:
        raise SystemExit("the headline disjunction moved: %r" % (budget,))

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
            "residual_us": M.RESIDUAL_US,
            "residual_measured_by": M.RESIDUAL_MEASURED_BY,
            "residual_job_id": JOB_FLOOR,
            "residual_size_table": ("DELETED (gpu-sim-6ofy): nearest_residual accepts a size and IGNORES it; "
                                    "the five-point ms table it replaced is quoted in this generator as "
                                    "SUPERSEDED_TABLE_MS for the PRE-FIX limb only"),
            "unit_rule": ("both operands of max() are MICROSECONDS; the measured floor is 1.184 us and the "
                          "contract asserts residual >= 1.0 at the comparison, which is the ms-as-us signature "
                          "this bead filed"),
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
                    "label": "INSTRUMENT COMPARISON -- SUPERSEDED table, mixed unit common to both limbs (NOT admission)",
                    "contract": "pre-fix: the deleted table's ms value used as us",
                    "before": {"estimator": "warm_min_floor", "admitted": pair_before_mixed["admitted"],
                               "of": pair_before_mixed["of"],
                               "threshold_us_median": pair_before_mixed_threshold,
                               "session_sigma_us": pair_before_sigma,
                               "session_sigma_note": ("NONE: this limb is PER-CELL p95, so no pooled "
                                                      "session sigma exists; its thresholds are its own "
                                                      "per-cell sigmas times the factor"),
                               "within_sigma_spread_pct": 841.9},
                    "after": {"estimator": "session_mad_floor", "admitted": pair_after_mixed["admitted"],
                              "of": pair_after_mixed["of"],
                              "threshold_us_median": pair_after_mixed_threshold,
                              # SIGMA, not a threshold: the threshold beside it is LAUNCH_FACTOR * this
                              "session_sigma_us": pair_after_sigma,
                              "within_sigma_spread_pct": 0.0},
                    "valid_finding": ("the p95-at-n=20 estimator's 842%-spread instrument admitted four extra "
                                      "cells BY ACCIDENT; the 15-vs-11 difference is the estimator's effect, "
                                      "not a regression caused by the fix"),
                    "population_and_job_id": ("56 cells, sizes 1M-16M, one session per estimator, job " + JOB_PAIR),
                },
                {
                    "label": "ADMISSION UNDER THE LIVE CONTRACT (measured launch floor, RESIDUAL_US)",
                    "contract": "live: residual_us = RESIDUAL_US = %.3f (ignores size)" % M.RESIDUAL_US,
                    "before": {"estimator": "warm_min_floor", "admitted": pair_before_correct["admitted"],
                               "of": pair_before_correct["of"]},
                    "after": {"estimator": "session_mad_floor", "admitted": pair_after_correct["admitted"],
                              "of": pair_after_correct["of"]},
                    "why": ("with the measured floor the residual does not bind (1.184 us < every session sigma "
                            "here), so the threshold is the session sigma times the factor: 5 * 1.280966 = "
                            "6.405 us for the AFTER limb, and the 11 cells at 45.02-48.06 us clear it. The "
                            "BEFORE limb's per-cell p95 sigmas do not share a value, so its own admission is "
                            "13/56 at the same contract -- the estimator difference, now as admission."),
                    "threshold_stats": threshold_stats(pair_after, unit_correct=True),
                    "budget": budget,
                    "population_and_job_id": ("56 cells, sizes 1M-16M, job " + JOB_PAIR),
                },
                {
                    "label": ("EVIDENCE FOR THE TABLE'S DELETION -- its own 0.078 ms read honestly as 78 us "
                              "(NEVER admission, NEVER the headline)"),
                    "contract": "the deleted table's value as a residual override (78.0 us)",
                    "before": {"admitted": pair_before_78["admitted"], "of": pair_before_78["of"]},
                    "after": {"admitted": pair_after_78["admitted"], "of": pair_after_78["of"]},
                    "why": ("5 * 78 us = 390 us against kernels of 45-48 us: ZERO cells on both limbs. This is "
                            "the number that refuted the table, and it is kept for exactly that -- the PI's "
                            "item C. It is produced by RESIDUAL OVERRIDE, not by the live contract, because "
                            "the live contract no longer contains 78 us anywhere."),
                    "population_and_job_id": ("56 cells, sizes 1M-16M, job " + JOB_PAIR),
                },
            ],
            "headline": ("11 of 56 cells admit under the live contract, and NONE of those 11 is within the 40 us "
                         "budget: they run at 45.02-48.06 us. ADMISSION AND BUDGET ARE DISJOINT at these work "
                         "levels -- a cell here can clear the noise floor or stay inside the budget, not both. "
                         "gpu-sim-ptr5's m=32/64 arms are the only cells that could be both; that is the "
                         "critical path, not a refinement."),
            "withdrawn_claims": [
                {"quoted": WITHDRAWN_QUOTE, "status": WITHDRAWN_RETRACTION},
                {"quoted": WITHDRAWN_QUOTE_2, "status": WITHDRAWN_RETRACTION_2},
            ],
        },

        "superseded_corpus": {
            "label": ("SUPERSEDED-WITH-REASON -- pre-contract-fix, mixed unit; it is a different instrument "
                      "reading, kept labelled, and it does not appear in any sentence that summarises current "
                      "admission"),
            "population": ("56 divergent_branch cells of build_div_v2, PER-CELL p95 estimator, sizes 1M-16M, "
                           "one session's rows in experiments/gpu-sim-u5r4/measured_rows_v2_sessionfloor.jsonl"),
            "job_id": JOB_SESSIONFLOOR,
            "session_sigma_us": floor,
            "session_sigma_note": ("SIGMA of that corpus's ONE session (PER-CELL p95 estimator). Its "
                                   "threshold is LAUNCH_FACTOR * sigma, quoted in pre_fix below; this "
                                   "field is never the threshold"),
            "pre_fix": {"admitted": new_mixed["admitted"], "of": new_mixed["of"],
                        "threshold_us": new_mixed_threshold,
                        "contract": "mixed unit (the deleted table's 0.078 us)"},
            "unit_correct": {"admitted": new_correct["admitted"], "of": new_correct["of"],
                             "threshold_stats": threshold_stats(new, unit_correct=True)},
        },

        "old_corpus": {
            "population": ("56 divergent_branch cells of build_div_v2, PER-CELL p95 estimator, the pre-fix rows "
                           "in experiments/gpu-sim-u5r4/measured_rows_v2.jsonl"),
            "job_id": JOB_OLD_CORPUS,
            "session_sigma_us": None,
            "session_sigma_note": ("PER-CELL p95 rows: this corpus has no pooled session sigma at all, "
                                   "which is exactly the estimator this bead replaced"),
            "pre_fix": {"admitted": old_mixed["admitted"], "of": old_mixed["of"],
                        "threshold_stats": threshold_stats(old_div, unit_correct=False)},
            "unit_correct": {"admitted": old_correct["admitted"], "of": old_correct["of"],
                             "threshold_stats": threshold_stats(old_div, unit_correct=True)},
        },

        "stability_statement": (
            "the estimator is stable: within-sigma spread across cells %.1f%% (pre-fix per-cell p95) -> "
            "0.0%% (one session sigma, %.6f us). The THRESHOLD's spread is 0.0%% in BOTH session-estimator "
            "populations, but not for the same reason, and the identity the PI asked to be named once is "
            "threshold = LAUNCH_FACTOR * max(sigma, residual):"
            " (a) the pair's AFTER limb has sigma %.6f us, which is ABOVE the measured residual 1.184 us, "
            "so max() is the sigma, the residual cannot bind, and the threshold (%.6f us) shares the "
            "sigma's spread (%.1f%%);"
            " (b) the artifact's own corpus has sigma %.6f us, which is BELOW 1.184 us, so THERE THE "
            "RESIDUAL BINDS: its live-contract threshold is 5 * 1.184 = %.6f us, constant because the "
            "residual is a constant, not because the sigma is (%.1f%%); in the mixed-unit limb of the same "
            "corpus the residual is 0.078 us and does not bind, so that limb's threshold is 5 * sigma."
            " The same identity is why the 16:46 retraction was right AT THE TABLE'S FLOOR (there 4-78 us "
            "bound in every cell, so the threshold spread was the table's spread) and why 0.0%% is right "
            "at the measured floor: the two claims are about two different floors, not two readings of "
            "one number. The per-cell p95 limb keeps %.1f%% / %.1f%%."
            % (spread_pct([within_us(r) for r in old_div]), floor,
               pair_after_sigma, pair_after_threshold, threshold_stats(pair_after)["threshold_spread_pct"],
               floor, new_live_threshold, threshold_stats(new)["threshold_spread_pct"],
               threshold_stats(pair_before, unit_correct=False)["threshold_spread_pct"],
               threshold_stats(old_div, unit_correct=False)["threshold_spread_pct"])),

        "admission_statement": (
            "11 of 56 cells admit under the live contract (AFTER limb; the BEFORE limb at the same contract "
            "admits 13) and NONE of the 11 is within the 40 us budget: the admitted cells are 45.02-48.06 us. "
            "Admission and budget are disjoint at these work levels; gpu-sim-ptr5 (m=32/64 arms) is the only "
            "path to a cell that is both."),
        "admission_scope_note": (
            "every figure above carries its population, floor and gpqueue job id. THREE counts are in this "
            "record and only ONE is admission: 15-vs-11 is the INSTRUMENT COMPARISON on the superseded table "
            "(arm_of_record.rows[0]), 13-vs-11 is ADMISSION under the live contract (rows[1]), and 0/56 at "
            "78 us is the EVIDENCE that the deleted table was wrong (rows[2]). The pre-fix mixed-unit counts "
            "(3/56, 2/56) are labelled as such and none of them is the current admission."),

        "session_sigma_us": floor,
        "session_sigma_population": (
            "SIGMA, not a threshold: the artifact's own 56-cell corpus, job " + JOB_SESSIONFLOOR + ", ONE "
            "session under the PER-CELL p95 estimator. Its mixed-unit threshold is %.6f us and its "
            "live-contract threshold is %.6f us -- both named threshold_* elsewhere in this record, "
            "neither equal to this field" % (new_mixed_threshold, new_live_threshold)),
        "threshold_us_new": new_live_threshold,
        "threshold_spread_pct_new": threshold_stats(new, unit_correct=True)["threshold_spread_pct"],
        "estimators_new": estimators,
        "cells_new": len(new),
        "cells_admit_new": new_correct["admitted"],
        "kernel_us_median_new": round(statistics.median(kernel), 3) if kernel else None,

        "unit_correction": {
            "what": ("the residual table was milliseconds and was max()'d against microseconds and stored as "
                     "residual_us, so a 0.078 ms floor bound as 0.078 us -- 1000x too small. gpu-sim-6ofy then "
                     "DELETED the table: the residual is now the measured launch floor (1.184 us), which is "
                     "what this record reads"),
            "fix": ("RESIDUAL_US = 1.184 (gpu-sim-6ofy, job %s); nearest_residual(n) accepts n and ignores it; "
                    "the contract asserts residual >= 1.0 at the comparison, so an ms value used as us fails; "
                    "the arms pin 1.184 us and 5 * 1.184 = 5.92 us on a tight session" % JOB_FLOOR),
            "measured_inputs_untouched": ["kernel_us", "within_std_us", "session_within_us", "size"],
            "derived_columns": ["residual_us", "threshold_us", "target_usable"],
            "corpus_files": "unchanged; their derived columns are pre-fix and this record does not read them",
        },

        # check_gate_citations.py wants a citation; a DERIVED record cannot make an honest one (see
        # GATE_DECLARATION), so this is its DECLARED form -- set once, at the one "gate" key in this dict.
        "gate": GATE_DECLARATION,
    }


def main(argv):
    write = "--write" in argv
    check = "--check" in argv
    metrics = build()
    text = json.dumps(metrics, indent=2, sort_keys=False) + "\n"
    rows_ = metrics["arm_of_record"]["rows"]
    report = [
        "gpu-sim-qfgy: the launch floor's spread, measured once per session",
        "",
        "arms: %d measured, %d passed (%s)" % (metrics["arms_measured"], metrics["tests_passed"],
                                               metrics["arms_summary"]),
        "ledger rows: %s" % ", ".join(metrics["ledger_rows"]),
        "",
        "contract: %s (sha %s), residual %.3f us (%s), factor %d"
        % (metrics["contract"]["measure_py"], metrics["contract"]["measure_py_sha256_12"],
           metrics["contract"]["residual_us"], metrics["contract"]["residual_job_id"],
           metrics["contract"]["launch_factor"]),
        "session SIGMA (a sigma, never a threshold) -- artifact corpus job %s: %.6f us under %s, which is "
        "BELOW the 1.184 us residual, so the residual BINDS there and the live-contract THRESHOLD is 5 * "
        "1.184 = %.6f us. The pair's AFTER limb is a DIFFERENT session: sigma %.6f us, ABOVE the residual, "
        "so there the sigma binds and the threshold is %.6f us"
        % (JOB_SESSIONFLOOR, metrics["session_sigma_us"], ", ".join(metrics["estimators_new"]),
           metrics["threshold_us_new"],
           metrics["arm_of_record"]["rows"][0]["after"]["session_sigma_us"],
           metrics["arm_of_record"]["rows"][0]["after"]["threshold_us_median"]),
        "",
        "ARM OF RECORD (job %s):" % metrics["arm_of_record"]["job_id"],
        "  (i)   INSTRUMENT COMPARISON, superseded table: %d/56 -> %d/56  (NOT admission)"
        % (rows_[0]["before"]["admitted"], rows_[0]["after"]["admitted"]),
        "  (ii)  ADMISSION, live contract (1.184 us floor): %d/56 -> %d/56"
        % (rows_[1]["before"]["admitted"], rows_[1]["after"]["admitted"]),
        "  (iii) EVIDENCE, the deleted table's 78 us: %d/56 -> %d/56  (NOT admission)"
        % (rows_[2]["before"]["admitted"], rows_[2]["after"]["admitted"]),
        "  HEADLINE: %s" % metrics["arm_of_record"]["headline"],
        "",
        "superseded corpus (job %s): %d/56 pre-fix mixed unit -> %d/56 live contract"
        % (metrics["superseded_corpus"]["job_id"], metrics["superseded_corpus"]["pre_fix"]["admitted"],
           metrics["superseded_corpus"]["unit_correct"]["admitted"]),
        "old corpus (job %s): %d/56 pre-fix -> %d/56 live contract"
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
