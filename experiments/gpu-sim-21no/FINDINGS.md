# gpu-sim-21no — which multiplier lifts a v2 cell clear of the launch floor

## The question this bead owns

v2's small cells do 1–4 µs of kernel work per dispatch against an empty-launch floor that jitters by a few
microseconds, so their signal sits INSIDE the noise (under the session-floor estimator the arm admitted 2 of
56 cells on the measured corpus). The bead's two options: **A** accept that and rescope "in-range", or **B**
raise the work per cell. Option B needs one number — the multiplier that lifts the SMALLEST cell clear of the
floor, applied to every cell so the sweep axis stays comparable — and this artifact measures it.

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

Marginal work is linear in K at **1.298 µs per pass**. The 40 µs target the bead names is crossed between
K=32 (39.42 µs) and K=64 (81.79 µs); the least-squares crossing is **30.8 passes**, so **32 passes is the
multiplier within measurement noise** and 64 is the first point measured comfortably clear
(`k_star = 64`, `k_below_for_scale = 32 @ 39.42 µs`). The same K with **8** dispatches per region gives 81.85 µs
against 81.79 µs at one — the lever is the pass count, not the region length (the independence check).

Threshold in this record: 5 × the session-level sigma of this run's own small-cell empty medians
(1.4826×MAD) = **2.61 µs**, so k\*=64's 81.79 µs is **31.3×** the threshold — and even K=32 (39.42 µs) is 15.1×.

## What this says to the decision

* **B works, with one knob: passes per dispatch.** 32 passes puts the smallest cell at ~39 µs of work and
  64 at ~82 µs; the same pass count multiplies every cell's work by the same factor, so the sweep axis is
  untouched and cells stay comparable (the bead explicitly forbids a per-cell multiplier).
* **B does not work by repeating the dispatch.** The marginal work is flat in m; a proposal that lengthens the
  timed region without changing what one dispatch does measures the same sub-microsecond kernel.
* This record does not choose A or B — it supplies the number B needs. The size axis is then swept by WORK
  per dispatch (K), which is the reviewer's reading of the option.

## Reproduce

```
bash experiments/gpu-sim-21no/run.sh --measure   # re-derive metrics.json + output.log from committed rows
bash experiments/gpu-sim-21no/run.sh --verify    # re-derive and compare with the committed bytes
bash experiments/gpu-sim-21no/run.sh --collect   # NEW device measurement through gpqueue (not run by the gate)
```

Both sweep commands are cited in `job.json` by queue job id; their committed rows files are the only measured
input, and everything in `metrics.json` is derived from them with the pins in `run.sh`.
