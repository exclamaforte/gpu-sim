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

## The unit correction (same contract, and it changes the conclusion)

The residual table `RESIDUAL` is **milliseconds** (0.004–0.078 ms) and was `max()`'d against microseconds,
then stored under the name `residual_us`. The latent consequence: while the per-cell sigma was 0.3–3 µs the
residual never bound; once the session estimator collapsed the sigma to ~1 µs, a 0.078 ms residual still
read as 0.078 µs and the floor stayed 5.2 µs instead of 390 µs.

The contract now converts once (`RESIDUAL_MS`, `nearest_residual` returns µs), asserts the unit at the
comparison, and the arm pins `nearest_residual(262144) == 78.0` µs and `threshold_us == 390.0` µs so a revert
to ms fails. The record re-derives every residual/threshold/admission from the committed `kernel_us`,
`within_us` and size through the live contract; the corpora's stored derived columns are PRE-FIX and are
not read.

## What is ESTABLISHED (this bead)

Matched-pair measurement on the device, one session per estimator, gpqueue job
**`20261206t144146-490d27ec`** (the pair's own rows are committed as
`experiments/gpu-sim-qfgy/pair_20261206_{before,after}.jsonl`):

| quantity | BEFORE (per-cell p95) | AFTER (session MAD) |
|---|---|---|
| within-sigma spread across cells | 841.9% | **0.0%** |
| admitted, PRE-FIX floor (mixed unit) | 15/56 | 11/56 |
| admitted, UNIT-CORRECT contract | **0/56** | **0/56** |
| threshold spread, unit-correct | 274.1% | 274.1% |

The instrument finding survives: the p95 estimator's 842%-spread instrument admitted four extra cells **by
accident**, so a 15-vs-11 difference from it is not a measurement of anything. The unit correction changes
the conclusion: the unit-correct floor on the pair's 16M cells is `5 * 27 µs = 135 µs` against kernels of
45–48 µs, so **neither estimator admits a cell**.

**The withdrawn claim, quoted and retracted** (PI, 14:54 → 16:46): *"the 842% spread was the artifact and
the 11/56 is a REAL PROPERTY OF THE ARMS."* With the unit corrected the pair admits 0/56. The 11 was an
artifact of the **same unit bug**, in the opposite direction from what the ruling assumed: the bug made the
threshold small, which is exactly why sub-floor cells appeared to pass. The 842% finding survives; the count
does not.

**The "0.0% threshold spread" claim is also retracted.** It was computed on the mixed unit, where the
residual was negligible and the threshold was just 5×session sigma. Unit-corrected, the size-dependent
residual floor (4–78 µs) is larger than every session sigma here and **binds in every cell**, so the
threshold spread is 94.9% (the artifact corpus) / 274.1% (the pair) on **both** limbs. What the session
estimator makes stable is the **within-sigma** (1023.6% / 841.9% → 0.0%), not the threshold.

## Admission, with populations

Every figure carries its population, floor and gpqueue job id; none of the pre-fix counts is the current
admission.

* **Arm of record — the pair, job `20261206t144146-490d27ec`** (56 cells, sizes 1M–16M, one session per
  estimator). Two labelled rows: (i) instrument comparison **15 → 11** on the pre-fix floor with the mixed
  unit common to both limbs; (ii) admission under the unit-correct contract **0/56 on both limbs**.
* **The artifact's own 56-cell corpus, job `20261202t122702-990b9d47`** (build_div_v2, one session, floor
  1.044 µs): **SUPERSEDED-WITH-REASON** — pre-contract-fix, mixed unit. Its 2/56 was measured against a
  mixed-unit floor of 5.219 µs; under the unit-correct contract it is 0/56 (floor 390 µs vs kernels
  5.9/6.2 µs). It stays labelled and out of any sentence that summarises current admission.
* **The pre-fix 56-cell corpus, job `20261103t102403-9457806c`**: 3/56 under the mixed unit, 0/56 under the
  unit-correct contract.

**The headline admission figure is 0/56 until gpu-sim-ptr5 changes the cells.** The v2 contract, correctly
implemented, admits **zero** cells at these work levels — that is the contract telling the truth about arms
that do too little work. ptr5 (m=32/64 arms) is the **only** path by which this contract can admit
anything: not a refinement, the critical path.

## The stage this bead also fixed (`scripts/check_metrics_staleness.py`)

The 96l8 staleness stage demanded a declared measuring mode for **every artifact whose files a branch
touches**. This bead must edit the shared measurer under `experiments/gpu-sim-8zqr/`, whose `metrics.json`
embeds gpqueue job ids/states/timestamps and authored prose — a generator could only reproduce it by
**inventing queue state**, which is the failure the stage exists to prevent, inverted.

Per PI ruling, the stage is now scoped to artifacts whose **record** the branch changes:
`metrics.json`, `measure.json`, `job.json`, `RUN.json`, `manifest.json`, any `*.jsonl` / `*.csv` rows, and
anything an artifact's own `measure.json` lists as an output (`is_record` + `RECORD_NAMES`, each name
carrying its reason). Code — `run.sh`, `gen_metrics.py`, a shared measurer — is not a record: such a branch
claims no numbers, so there is nothing to re-measure. The declaration requirement is unchanged for
record-changing artifacts, and the plant
(`tests/test_qfgy_staleness_scope.py::…::test_a_code_only_edit_is_not_asked_for_a_declaration`) fails when
the scope is widened again (`qfgy_stage_scope_all_files`).

## Reproduce

```
bash experiments/gpu-sim-qfgy/run.sh --measure    # rewrites metrics.json and output.log from committed bytes
bash experiments/gpu-sim-qfgy/run.sh --verify     # re-derives in memory and compares with them
```

Both run with `CUDA_VISIBLE_DEVICES=""` and five thread pins; the arms execute inside the measuring mode, so
the gate's re-execution is what validates them. The device runs are cited by queue job id (external state);
they are not re-derived here by design.
