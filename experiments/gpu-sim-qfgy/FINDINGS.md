# gpu-sim-qfgy — the launch floor's spread, measured once per session

## The defect

The v2 measurement contract decides a cell's usability with `threshold = 5 * max(within_us, residual)`,
where `within_us = (p95 - p05) / 3.29 * 1000` over ~20 warm launches **of that cell**. At n=20 the "p95"
index is `int(20 * 0.95) = 19` — the **maximum**. So one slow launch set the threshold for the whole cell,
and the cold first launch was the maximum in 75% of measured runs.

Measured consequence in the committed pre-fix rows (`experiments/gpu-sim-u5r4/measured_rows_v2.jsonl`,
this arm's 56 `divergent_branch` rows): per-cell thresholds from **2.869 µs to 106.164 µs**, a spread of
**1023.6% around their median (10.091 µs)**. (The same file also holds 24 `gemm_naive` rows, whose thresholds
are exactly 5×residual -- a compute-bound residual floor, not this estimator; they are excluded here, and their
0.135 µs minimum is not this corpus's.) Admission was a lottery over which cell happened to catch a slow launch, not a property of
the cell.

## The fix (`experiments/gpu-sim-8zqr/measure.py`)

Measure **one session floor** before the sweep and give it to every cell:

* 60 empty launches, pooled from the first spec's empty binary, **the first 5 discarded** (the cold launch
  is the one that inflates the tail);
* `sigma = 1.4826 * MAD` in microseconds — still a sigma estimate (the factor makes it equal the standard
  deviation for a normal sample), so `5 * sigma` keeps the contract's meaning, but a single outlier cannot
  move it;
* every row records the estimator it used (`session_mad_floor`, or `warm_min_floor` for callers that measure
  no session floor — the per-cell formula survives only as that documented fallback).

## What is ESTABLISHED (this bead)

Measured on the device, one session, gpqueue job **`20261202t122702-990b9d47`** (exit 0, 56 cells,
`build_div_v2`; rows in `experiments/gpu-sim-u5r4/measured_rows_v2_sessionfloor.jsonl`):

| quantity | pre-fix rows | this session |
|---|---|---|
| threshold spread across cells | 1023.6% | **0.0%** |
| threshold | 2.869 – 106.164 µs (median 10.091) | one value, **5.219 µs** |
| session floor | — | **1.044 µs** from 60 warm launches |

Matched-pair arms (`tests/test_qfgy_session_floor.py`), both driven through the real estimator:

* the **pre-fix** estimator moves **>5×** on one slow launch (the negative control, reproduced line for
  line from the old formula);
* the **session** estimator moves **<10%** on the same change — the reviewer's acceptance criterion;
* a cold first launch is discarded; every cell in a session shares one threshold; a tight session still
  cannot admit below `5 * residual`.

## What is NOT claimed

**No admission number is quoted for any other corpus** (PI ruling, 2026-12-02). On *these* 56 cells the
admission under the stable floor is **2 of 56 cells** (`metrics.json.admission_statement`), because these
cells sit 0–2 µs above the floor (median `kernel_us` 1.70 µs). The reviewer's 11–12-cell curve belongs to a
corpus whose cells reach ~6 µs; citing it here would be the same error as citing an unrelated run. Raising
admission on this corpus is **gpu-sim-21no** (raise the work per cell), not a weaker estimator — and the 5×
multiplier is unchanged.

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
the gate's re-execution is what validates them. The device run itself is cited by queue job id (external
state); it is not re-derived here by design.
