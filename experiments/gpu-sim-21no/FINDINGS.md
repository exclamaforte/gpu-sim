# gpu-sim-21no — which multiplier lifts a v2 cell clear of the launch floor

## The question this bead owns

v2's small cells do 1–4 µs of kernel work per dispatch against an empty-launch floor that jitters by a few
microseconds, so their signal sits INSIDE the noise. The bead's two options: **A** accept that and rescope
"in-range", or **B** raise the work per cell. Option B needs one number — the multiplier that lifts the
SMALLEST cell clear of the floor, applied to every cell so the sweep axis stays comparable — and this artifact
measures the two candidate knobs. No admission count is claimed here: the arm's corpus and its numbers belong
to the follow-up bead, and quoting them from another corpus would be exactly the provenance defect the rest of
this record was rewritten to remove.

## Sweep 1 — repeating the dispatch does NOT work (job `20261202t144221-268ee7cf`)

The same dispatch repeated m ∈ {1,2,4,8,16,32} times inside one `cudaEvent` pair, empty and scale measured at
the same m (`bench.py`, rows in `rows.jsonl`):

| cell | marginal work at m=1 | at m=32 | timed region |
|---|---|---|---|
| small (4096×64) | 0.544 µs | 0.313 µs | 0.0044 → 0.0814 ms |
| large (65536×256) | 0.896 µs | 0.512 µs | 0.0327 → 1.0097 ms |

The region grows by m — that is arithmetic — and the **marginal work does not grow at all**. Repetition
amortizes per-REGION overhead, which is not what these cells are limited by, so this half of option B cannot
move a cell out of the floor's noise. The record states exactly that ("flat within 2x") from the marginal
column; the arm `test_repeating_the_dispatch_does_not_raise_the_marginal_work` fails if the record is ever
summarised from the region instead (mutation `21no_repeats_ratio_from_region`).

## Sweep 2 — passes over the buffer DO work (job `20261202t144348-5d8675d2`)

Each dispatch makes K passes over the whole buffer with the cell's grid/block unchanged (`bench_inner.py`,
rows in `rows_inner.jsonl`). Small cell, one dispatch per region:

| K | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| µs/dispatch | 1.76 | 0.32 | 2.27 | 8.99 | 19.07 | **39.42** | **81.79** |

Marginal work is linear in K **at and above K=8**: a least-squares line over those four points is
**1.3016 µs per pass** with intercept **−1.728 µs** and a **maximum absolute residual of 0.499 µs**, so the
word "linear" carries its range and its residuals rather than standing on its own. K=1/2/4 (1.76 / 0.32 /
2.27 µs) are non-monotone: they sit inside the launch floor's own jitter and are excluded from the fit, shown
above precisely so a reader can see what was excluded.

The 40 µs target the bead names is crossed between K=32 (39.42 µs) and K=64 (81.79 µs). **The least-squares
line crosses at 32.1 passes**; `target/slope` through the origin gives 30.7 passes and is reported separately,
because calling that number "the least-squares crossing" was exactly the mislabel the review caught. The same K
with **8** dispatches per region gives 81.85 µs against 81.79 µs at one — the lever is the pass count, not the
region length (the independence check, which also compares against the row at the SAME pass count).

Threshold in this record: 5 × the qfgy contract's **1.4826 × MAD** of this run's **7** small-cell
single-dispatch empty medians = **2.61 µs** (the earlier basis string said "11 cells-of-the-sweep"; the sigma is
computed over the 7 filtered medians, and the record now says so). The first measured point over the 40 µs
target (K=64, 81.79 µs) is **31.3×** the threshold, and even K=32 (39.42 µs) is 15.1×. The factor is read from
`experiments/gpu-sim-8zqr/measure.py:robust_sigma_us` when that module carries it, and falls back to the same
contract constant when the tree predates gpu-sim-qfgy.

At THIS commit that second state is the one: `experiments/gpu-sim-8zqr/measure.py` defines no
`robust_sigma_us`, so the record uses the typed constant and says in words that the qfgy estimator is not in
the tree -- `estimator.source` is a COMPUTED field ('contract-constant: ... does not exist in this tree at this
commit'), not a claim about a function. The moment gpu-sim-qfgy lands, the same code path calls that function
and the provenance flips to 'called: ...'; `test_if_the_tree_defines_the_estimator_the_record_must_call_it`
inspects the tree at HEAD and FAILS if the function is present while the record still uses the literal. That is
what makes "import it, do not copy it" enforced by a test instead of by a reviewer remembering. The absent case
is driven too (`test_the_provenance_is_computed_and_the_absent_case_is_reachable` runs both states through stub
modules, so the arm is not a literal checking itself).

## What this measures, and what it deliberately does not decide

* **Passes per dispatch are the knob with range.** The marginal work grows linearly from K=8 upward, so a pass
  count can lift a cell clear of the floor; the same pass count multiplies every cell's work by the same factor,
  so a sweep axis built on it stays comparable (the bead forbids a per-cell multiplier).
* **Repeating the dispatch is not that knob.** The marginal work is flat in m; lengthening the timed region
  without changing what one dispatch does measures the same sub-microsecond kernel.
* **This record does NOT select a multiplier, and claims no admission count.** The A/B decision and the
  56-cell re-run are a separate PI-scoped bead, so the numbers above are the input to that decision rather than
  a decision made here.

## Reproduce

```
bash experiments/gpu-sim-21no/run.sh --measure   # re-derive metrics.json + output.log from committed rows
bash experiments/gpu-sim-21no/run.sh --verify    # re-derive and compare with the committed bytes
bash experiments/gpu-sim-21no/run.sh --collect   # NEW device measurement through gpqueue (not run by the gate)
```

Both sweep commands are cited in `job.json` by queue job id; their committed rows files are the only measured
input, and everything in `metrics.json` is derived from them with the pins in `run.sh`.
