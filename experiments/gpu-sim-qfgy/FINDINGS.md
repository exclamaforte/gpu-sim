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

Measure **one session sigma** before the sweep (the estimator's floor estimate) and give it to every cell:

* 60 empty launches, pooled from the first spec's empty binary, **the first 5 discarded** (the cold launch
  is the one that inflates the tail);
* `sigma = 1.4826 * MAD` in microseconds — still a sigma estimate (the factor makes it equal the standard
  deviation for a normal sample), so `5 * sigma` keeps the contract's meaning, but a single outlier cannot
  move it;
* every row records the estimator it used (`session_mad_floor`, or `warm_min_floor` for callers that measure
  no session sigma — the per-cell formula survives only as that documented fallback).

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
* at the **measured** floor (1.184 µs) the residual does **not** bind **on the pair's AFTER limb**, whose
  session sigma is 1.280966 µs — larger than 1.184 — so there the threshold is `5 × session sigma` =
  6.404832 µs and **11/56** cells clear it. On the artifact's OWN corpus the sigma is 1.04375 µs, which is
  **below** the residual, so the residual binds there and the live threshold is 5 × 1.184 = 5.92 µs (the
  count is 1/56 either way). Which term binds is a property of the POPULATION, not of the contract — that
  is the sentence this record used to get wrong.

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
| threshold spread, live contract | 813.9% | **0.0%** (6.405 µs) | shared within the session limb (residual below the sigma there) |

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

**The "0.0% threshold spread" story, third state — stated as the identity it is.** The threshold is
`LAUNCH_FACTOR × max(session sigma, residual)`. At the deleted table's floor the residual was 4–78 µs and
bound in every cell, so the threshold spread was the table's spread, and the 16:46 retraction of the 0.0%
claim was right *at that floor*. At the measured floor, 1.184 µs, which term binds depends on the
population: the pair's AFTER limb (sigma 1.280966 µs) has the residual below its sigma, so `max` is the
sigma and the threshold's 0.0% spread **equals the sigma's**; the artifact's own corpus (sigma 1.04375 µs)
has the residual **above** its sigma, so the threshold is the constant 5 × 1.184 = 5.92 µs and the spread is
0.0% because the residual is constant. The two claims were about two different floors, not two readings of
one number; the per-cell p95 limb keeps 813.9% / 993.4%.

## Naming: one name per quantity

`session_floor_us` used to name **two different quantities** in this record's own files — a SIGMA (1.04375 µs,
the artifact corpus's one session) in `metrics.json` and a THRESHOLD (6.404832 µs = 5 × a *different*
session's sigma) in `pair_20261206.json`. Both numbers were arithmetically right; the name was not, and the
PI read the first as the second's floor and concluded the record contradicted itself. The fields are now
named for the quantity and carry their population:

| field | value | what it is |
|---|---|---|
| `session_sigma_us` (top level) | 1.04375 µs | SIGMA, artifact corpus job `20261202t122702-990b9d47`, one session |
| `threshold_us_new` | 5.92 µs | THRESHOLD for that corpus, `= 5 × max(1.04375, 1.184)`; the residual binds |
| row (i) `after.session_sigma_us` | 1.280966 µs | SIGMA, pair AFTER limb job `20261206t144146-490d27ec` |
| row (i) `after.threshold_us_median` | 6.404832 µs | THRESHOLD for that limb, `= 5 × sigma`; the residual does not bind |
| row (i) `before.session_sigma_us` | `null` | the BEFORE limb is per-cell p95: **no pooled sigma exists** |
| `superseded_corpus.session_sigma_us` | 1.04375 µs | SIGMA; its mixed-unit threshold is `pre_fix.threshold_us` = 5.218752 µs |

The same loose name was used in the PI's own edit list ("11/56 at the 6.404832 us session floor"), where
6.404832 is the threshold and 11/56 is right — so this is a naming fix, not a correction of anyone's
arithmetic. One place this record does NOT fix: `gpu-sim-6ofy`'s landed record still carries
`session_floor_us_by_session` for a dict of per-session warm-min empty-launch FLOORS (grid 1:
1.216 us x 4 sessions, 1.184 us x 1; RESIDUAL_US = 1.184 is their minimum), NOT sigmas — an earlier
reading mischaracterised it (premise check gpu-sim-zu6u); the sigma is qfgy's own
`after.session_sigma_us` 1.280966 us and the artifact-corpus sigma is 1.04375 us; that is another
bead's record and is reported to the PI rather than edited here.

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
