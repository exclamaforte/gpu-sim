# gpu-sim-qfgy — the launch floor's spread, measured once per session

## The defect

The v2 measurement contract decides a cell's usability with `threshold = 5 * max(within_us, residual)`,
where `within_us = (p95 - p05) / 3.29 * 1000` over ~20 warm launches **of that cell**. At n=20 the "p95"
index is `int(20 * 0.95) = 19` — the **maximum**. So one slow launch set the threshold for the whole cell,
and the cold first launch was the maximum in 75% of measured runs.

Measured consequence in the committed pre-fix rows (`experiments/gpu-sim-u5r4/measured_rows_v2.jsonl`,
this arm's 56 `divergent_branch` rows): the **within-sigma** runs from **0.574 µs to 21.233 µs**, a spread of
**1023.6% around its median (2.018 µs)**. (The same file also holds 24 `gemm_naive` rows, whose thresholds
are exactly 5×residual -- a compute-bound residual floor, not this estimator; they are excluded here.) The
threshold inherited that spread, so admission was a lottery over which cell happened to catch a slow
launch, not a property of the cell.

## The fix (`experiments/gpu-sim-8zqr/measure.py`)

Measure **one session floor** before the sweep and give it to every cell:

* 60 empty launches, pooled from the first spec's empty binary, **the first 5 discarded** (the cold launch
  is the one that inflates the tail);
* `sigma = 1.4826 * MAD` in microseconds — still a sigma estimate (the factor makes it equal the standard
  deviation for a normal sample), so `5 * sigma` keeps the contract's meaning, but a single outlier cannot
  move it;
* every row records the estimator it used (`session_mad_floor`, or `warm_min_floor` for callers that measure
  no session floor — the per-cell formula survives only as that documented fallback).

## The residual is now a MEASURED floor, not a table

`gpu-sim-6ofy` (landed at `2c6dfe89`) **deleted** the five-point residual table and replaced it with the
launch, measured: `RESIDUAL_US = 1.184` µs (`experiments/gpu-sim-6ofy`, gpqueue job
`20261206t234955-423de90d`; 20 warm + 20 event-timed empty launches over 5 sessions × 4 reps:
1.184/1.216/1.216/1.216/1.216 µs). `nearest_residual(n)` accepts `n` and **ignores** it. The contract
asserts `residual >= 1.0` at the comparison, which is the millisecond-value-used-as-microseconds signature
this bead filed.

That measurement moved the conclusion a second time, and the record below is the third state of it:

* while the table was in place, the 0.078 ms value bound as **0.078 µs** (too small) and admission looked
  generous;
* table-or-table, read honestly as **78 µs**, it bound as `5 × 78 = 390 µs` (too large) and the count was
  0/56 — the number the PI's 16:46 ruling used;
* at the **measured** floor (1.184 µs) the residual does **not** bind (every session sigma here is larger),
  the threshold is `5 × session sigma` (6.404832 µs for the pair's AFTER limb), and **11/56** cells clear it.

## What is ESTABLISHED (this bead)

Matched-pair measurement on the device, one session per estimator, gpqueue job
**`20261206t144146-490d27ec`** (the pair's own rows are committed as
`experiments/gpu-sim-qfgy/pair_20261206_{before,after}.jsonl`):

| quantity | BEFORE (per-cell p95) | AFTER (session MAD) | reading |
|---|---|---|---|
| within-sigma spread across cells | 841.9% | **0.0%** | the estimator finding |
| admitted, **superseded table** (mixed unit) | 15/56 | 11/56 | INSTRUMENT COMPARISON, never admission |
| admitted, **live contract** (1.184 µs) | 13/56 | **11/56** | ADMISSION |
| admitted, the deleted table's 78 µs | 0/56 | 0/56 | EVIDENCE the table was wrong |
| threshold spread, live contract | 813.9% | **0.0%** (6.405 µs) | shared within the session limb |

**THE HEADLINE IS THE DISJUNCTION: 11 of 56 cells admit, and NONE of those 11 is within the 40 µs budget.**
The admitted cells run at **45.02–48.06 µs**, so admission and budget are **disjoint** at these work levels:
a cell can clear the noise floor or stay inside the budget, not both. `gpu-sim-ptr5`'s m=32/64 arms are the
only cells that could be both — that is the critical path, not a refinement.

The instrument finding survives: the p95 estimator's 842%-spread instrument admitted four extra cells **by
accident**, so the 15-vs-11 difference is the estimator's effect and not a regression caused by the fix.

**Both PI retractions, quoted and retracted** (they stay visible as retractions — item 5 of the rework):

1. *"the 842% spread was the artifact and the 11/56 is a REAL PROPERTY OF THE ARMS"* (14:54) — **retracted at
   16:46**. What survives is the estimator finding. What does not is the causal reading of 11 at 14:54.
2. *"with the unit corrected, the pair admits 0/56 — 5 × 27 µs = 135 µs against kernels of 45–48 µs"*
   (16:46) — **retracted by this rework**: 27 µs was the **deleted table's** 16 MiB value. At the measured
   floor the same kernels admit 11/56. The same constant was wrong in **both** directions (0.078 as µs is
   too small; 0.078 ms as 78 µs is too large), so a ruling computed with it inherited one error or the
   other. Keeping this retraction visible is the point: the 14:54 number came back, for the right reason
   this time.

**The "0.0% threshold spread" story, third state.** It was retracted at 16:46 because the table's floor
(4–78 µs) bound in every cell. With the measured floor it does **not** bind, so inside the
session-estimator limb the threshold **is** shared: 0.0% across the AFTER limb at 6.405 µs and 0.0% across
the artifact's own corpus at 5.92 µs. The per-cell p95 limb keeps 813.9% / 993.4%. The session estimator
therefore stabilises **both** the within-sigma and the threshold; the table's floor was what made the two
differ. This is measured here, not asserted: `gen_metrics.py` computes it and the arms pin the counts.

## Admission, with populations

Every figure carries its population, floor and gpqueue job id. **Three counts are in this record and only
one is admission:**

* **Arm of record — the pair, job `20261206t144146-490d27ec`** (56 cells, sizes 1M–16M, one session per
  estimator):
  (i) **instrument comparison 15 → 11** on the superseded table, mixed unit common to both limbs;
  (ii) **admission 13 → 11** under the live contract (measured floor);
  (iii) **evidence 0/56 → 0/56** for the deleted table's 78 µs.
* **The artifact's own 56-cell corpus, job `20261202t122702-990b9d47`** (build_div_v2, one session, sigma
  1.044 µs): **SUPERSEDED-WITH-REASON** — pre-contract-fix, mixed unit. 2/56 against the mixed-unit floor;
  **1/56** under the live contract. It stays labelled and out of any sentence that summarises current
  admission.
* **The pre-fix 56-cell corpus, job `20261103t102403-9457806c`**: 3/56 under the mixed-unit table,
  **1/56** under the live contract.

## The stale stage, and why this bead no longer changes it

The 96l8 staleness stage originally demanded a declared measuring mode for **every artifact whose files a
branch touches**, including a shared measurer's code, where a declaration would force the branch to invent a
reproduction that does not exist (`experiments/gpu-sim-8zqr/`'s `metrics.json` embeds gpqueue job
ids/states/timestamps and authored prose). This bead used to carry a scoping fix for that.

**That fix is now gpu-sim-a71c** (PI ruling, 2026-12-06 18:53, on gpu-sim-qfgy): a branch cannot fix the
stage that grades it, and the measured fact that settles it is that MAIN's unmodified checker passes this
tree. This bead keeps main's checker behaviour and cites main's checker as its staleness evidence:

```
python3 scripts/check_metrics_staleness.py --root . --base main
PASS: gpu-sim-qfgy: metrics.json matches a fresh measurement of this tree
```

The scoping change — RECORD_NAMES/RECORD_SUFFIXES, the is_record rule, the j27s composition, its arms and
its plant — lives in gpu-sim-a71c and is reviewed there on its own merits.

## Reproduce

```
bash experiments/gpu-sim-qfgy/run.sh --measure    # rewrites metrics.json and output.log from committed bytes
bash experiments/gpu-sim-qfgy/run.sh --verify     # re-derives in memory and compares with them
```

Both run with `CUDA_VISIBLE_DEVICES=""` and five thread pins; the arms execute inside the measuring mode, so
the gate's re-execution is what validates them. The device runs are cited by queue job id (external state);
they are not re-derived here by design.
