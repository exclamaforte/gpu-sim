# gpu-sim-6ofy: the launch residual, measured at the corpus's own geometries

**Answer in one line: the residual table is not the quantity it is named after -- it is 25.658x too
big at 1 MiB, 15.828x too big at 2 MiB, and 0.456x / 0.244x too SMALL at 4 / 8 MiB, i.e. not even
monotone -- but replacing it with the measured floor does not move the admission figure: it is 0/56
with the table, 0/56 with the measured floor, and 11/56 only when the residual term is deleted.**

Every number below is a value in `metrics.json` in this directory (the prose-number rule of
gpu-sim-4u8 applied by hand: the lint only scans `results.md`/`report.md`, so nothing enforces it
here but a reviewer).

Cross-bead citations: `experiments/gpu-sim-8zqr/measure.py` and `build.py` (the estimator and the
empty-baseline binary this measurement reuses, unchanged), and
`experiments/gpu-sim-qfgy/pair_20261206_after.jsonl` @ `37142f698dc8` (the 56-cell corpus, copied
field-for-field into `cells.json` with its sha256).

## 1. The definition, since none existed

**The launch residual of a cell is the empty-kernel launch floor at that cell's own launch geometry:
the warm minimum over 20 event-timed single launches of an empty kernel body on the cell's
(grid, block), after 20 warm launches.**

It is not invented here -- it is the quantity this repo's measurement code already derives every row
from, and the only launch quantity it has ever measured:

* `experiments/gpu-sim-8zqr/measure.py:34-47` -- `floor_ms()`: the warm minimum, with gpu-sim-mgxy's
  reason for discarding the cold launches and for using the minimum rather than the median;
* `experiments/gpu-sim-8zqr/measure.py:99` -- `dispatch_us`, that floor, stored beside every row;
* `experiments/gpu-sim-8zqr/build.py:87-118` -- the empty-baseline binary: 20 warm launches, then 20
  event-timed single launches on the cell's own `(grid, block)`;
* `experiments/gpu-sim-8zqr/measure.py:17-19` -- the `RESIDUAL` table and `nearest_residual()`.

**Acceptance item (i) cannot be satisfied as written.** The bead asks for "the method that produced
the five existing points", cited by file:line. There is no such method on record: the table entered
main in `7f75f210` with no body text, no job id, no session floor and no fit, and the PI's provenance
check of 2026-12-06 19:23 established that no file in the repo documents it. Nothing can be cited for
a route that was never written down. What is cited above is the substitute, and it is the defensible
one: the same artifact measures this quantity per cell on every row it writes, so a "residual" that
disagrees with it needs a reason, and there is none on record.

## 2. What was measured

One queued job, **`20261206t234955-423de90d`**, NVIDIA GeForce RTX 5090, `nvcc -arch=sm_120 -O2`,
180 process runs = 5 sessions x 4 reps x 9 geometries, 300 trials per geometry, series interleaved
geometry-major so host drift spreads across the whole curve instead of landing on one end. Raw
series: `rows_residual.jsonl` (committed, 181 lines, sha256 in `metrics.json`). Per-session floors
over the whole curve: 1.216, 1.216, 1.216, 1.216, 1.184 us -- the same to four significant figures in
five independent passes, which is what makes the numbers below floors rather than samples.

| grid (x block 256) | bytes | floor us | median run us | n trials |
|---|---|---|---|---|
| 1 | launch only | 1.184 | 1.232 | 300 |
| 64 | 16 KiB | 1.216 | 1.296 | 300 |
| 256 | 64 KiB | 1.28 | 1.344 | 300 |
| 1024 | 256 KiB | 1.6 | 1.632 | 300 |
| 4096 | 1 MiB | 3.04 | 3.136 | 300 |
| 8192 | 2 MiB | 4.928 | 4.992 | 300 |
| 16384 | 4 MiB | 8.768 | 8.944 | 300 |
| 32768 | 8 MiB | 16.384 | 16.88 | 300 |
| 65536 | 16 MiB | 31.616 | 31.824 | 300 |

The floor is a property of the LAUNCH GEOMETRY, not of the problem size: it runs from 1.184 us at one
block (a pure launch) to 31.616 us at 65536 blocks, and it is monotone in the grid: the median-run
column above rises with it, so the shape is not an artefact of the minimum. The size table the
contract consults is therefore the wrong SHAPE of object, before any of its values are examined: a
sizing by bytes can only be right by accident, and the measurement below is what that accident looks
like.

## 3. The five corpus residuals, and the table beside them

The corpus has exactly one `(grid, block)` per size (asserted in `cells.json`), so per-size and
per-cell residuals are the same quantity here -- no nearest-key lookup is needed to use them.

| size | measured floor us | table us | table / measured | measured threshold us | table threshold us |
|---|---|---|---|---|---|
| 1 MiB | 3.04 | 78.0 | 25.658 | 15.2 | 390.0 |
| 2 MiB | 4.928 | 78.0 | 15.828 | 24.64 | 390.0 |
| 4 MiB | 8.768 | 4.0 | 0.456 | 43.84 | 20.0 |
| 8 MiB | 16.384 | 4.0 | 0.244 | 81.92 | 20.0 |
| 16 MiB | 31.616 | 27.0 | 0.854 | 158.08 | 135.0 |

Three findings, in order of how much they cost:

1. **Acceptance item (iv) fires.** At 1 MiB and 2 MiB the table is 25.658x and 15.828x the measured
   floor -- far beyond the 2x the bead names.
2. **The table is wrong in BOTH directions.** At 4 and 8 MiB it is 0.456x and 0.244x the measured
   floor: it UNDER-states the bar by 2-4x exactly where the corpus's only admissible cells live, and
   at 16 MiB it is 0.854x. A single "it is too big" correction would have been wrong; the table has
   no consistent relationship with the quantity at all.
3. **The table is not monotone where the floor is**: its values fall 78.0 -> 4.0 as the grid grows
   while the measured floor rises 1.6 -> 31.616. And no measured floor anywhere on the curve
   reaches the table's 78.0 us maximum: the largest grid measured (65536 blocks) is 31.616 us, so the
   256 KiB entry (68.0 us) and the 1-2 MiB entry (78.0 us) name a launch geometry this device does
   not produce.

**Independent-session cross-check.** The corpus's own rows (`pair_20261206_after.jsonl`, qfgy's
session `20261206t144146-490d27ec`) carry their own per-cell `dispatch_us`, measured days of work
away. It agrees with this session's floors to a 0.0547 relative difference at worst (1 MiB: 3.216 vs
3.04), so the
quantity is reproducible across sessions and the disagreement with the table is a property of the
table, not of one night's host.

## 4. Admission, re-derived at the 40 us budget

Rule unchanged from the contract: `kernel_us > 0 and not grid_capped and kernel_us >= 5*max(within_us,
residual_us)`. Corpus: the 56 cells pinned in `cells.json`, whose own `within_us` is 1.281. The
published re-derivation (5.0 us -> 19/56, 6.405 us -> 11/56, 78.0 us -> 0/56) reproduces from the
pinned copy, which is what makes these rows a continuation of the PI's arithmetic rather than a new
corpus.

| row | residual used | threshold range us | admitted | admitted within 40 us |
|---|---|---|---|---|
| BEFORE | the table, unit-correct | 20.0 - 390.0 | 0/56 | 0 |
| AFTER | the measured floor at the cell's own geometry | 15.2 - 158.08 | 0/56 | 0 |
| LAUNCH | the measured pure-launch floor, grid 1x1 (1.184) | 6.405 | 11/56 | 0 |
| NONE | no residual term (5*within_us only) | 6.405 | 11/56 | 0 |

Two things follow, and the second is the one that matters:

* **The bead's premise about the 1-2 MiB cells does not hold.** Those 23 cells are not decided by the
  table: at 1 MiB their kernels are 1.472-3.104 us against a measured threshold of 15.2 us, and at
  2 MiB 2.048-3.168 us against 24.64 us -- below their OWN measured empty floor, so no residual the
  device can produce would admit them. The table made them fail by a larger factor; it did not decide
  them.
* **The 40 us budget admits nothing in any row.** The 11 cells that clear a launch-scale threshold are
  all at 16 MiB, with kernels 45.024-48.064 us -- above the budget. The 45 in-budget cells are all
  below the launch threshold. Said plainly: under this corpus's work levels, measurable and affordable
  are disjoint sets, and that is a property of the ARMS (ptr5's job), not of the residual.

## 5. The correction to the PI's ruling of 23:36, stated as arithmetic

The ruling's conclusion was that the 0/56 headline "appears ONLY when the floor is built from
RESIDUAL_MS = 78.0 us" (the same number as the table's 0.078 ms entry), and that 11/56 is "what this corpus admits against the floor the session
itself measured". The first half is not what this measurement shows, and the difference is not
pedantic:

* 0/56 appears at threshold 78.0 us (the table) **and** at every threshold from the measured floors:
  15.2, 24.64, 43.84, 81.92, 158.08 us. The table is one of five ways to get 0/56, not the only way.
* 11/56 appears at 6.405 us, which is `5 * within_us` -- the within-session sigma (1.281) with the
  residual deleted. The session's own measured LAUNCH floor is 1.184 us, and `5 * 1.184` is 5.92,
  below the 6.405 the within term forces; so the 11/56 is the corpus's answer to "no residual at
  all", and the sigma, not a launch, is what sets the bar.
* What survives from the ruling: the table has no derivation, it dominates the contract, and its
  value is contradicted by the artifact's own rows. What does not survive is the inference that the
  0/56 was a consequence of that value. **The 0/56 is a property of the arms**: 45 of 56 cells sit
  below 5x their own session sigma, and all 56 sit below 5x their own empty floor.

For ptr5 this is the operative sentence: 43/56 requires 32 cells to cross 6.405 us (43 - 11 = 32),
and the corpus has 45 cells to move. That is a statement about the multiplier's work per cell, and it
is now independent of which residual is adopted, since every launch-scale residual lands the bar in
the same 6.405 us place.

## 6. What this record does and does not establish

Established: the definition above; nine floors on this device with 300 trials each and five
reproducing sessions; the table's disagreement in both directions; the admission table's four rows;
the cross-session agreement of the quantity; and that the corpus's admission count is insensitive to
the residual once the residual is launch-shaped.

Not established, and not claimed: the block-size dependence of the floor (all corpus cells use block
256; 8zqr's corpus uses smaller blocks, which is why its whole dispatch column sits below 5 us, at or
near the pure-launch control); the
dependence on occupancy or on a non-empty body; any second device. Also not claimed: that the measured
floor is the residual the CONTRACT should adopt. There is a real definitional question and it is the
PI's to rule on, not this bead's:

* the empty floor at a cell's geometry is a *drain* (every thread of the grid still has to be
  scheduled and retired),
  and `measure.py:58-59` ALREADY subtracts it from `kernel_us` before comparing; requiring
  `kernel_us >= 5 * drain` therefore charges the cell for the same overhead twice. The LAUNCH row (grid
  1x1, 1.184 us) is the variant that does not double-count, and it lands on the same 11/56 as deleting
  the term;
* the alternative is to stop consulting a table altogether and use the per-cell `dispatch_us` the row
  already carries -- which is exactly what the "AFTER" row does, and it is self-consistent by
  construction.

This commit changes no constant: `RESIDUAL`/`RESIDUAL_MS` is untouched, and the BEFORE row imports it
from `measure.py` so that any change to it fails this artifact's `--check` until the measurement is
redone in the same commit (acceptance item (v)). gpu-sim-qfgy owns that file's unit fix on its own
branch; editing it here would manufacture a conflict in a branch under review.

## 7. Reproduce

```
bash experiments/gpu-sim-6ofy/run.sh --verify     # CPU: metrics.json must equal what the rows derive
bash experiments/gpu-sim-6ofy/run.sh --measure    # the declared measuring mode (rewrites metrics.json)
python3 -m pytest tests/test_6ofy_residual_floor.py -q
```

The device path is `device_run.sh` through `scripts/gpu_run.sh` (job id above); it rebuilds the nine
empty-launch binaries with `nvcc` and rewrites `rows_residual.jsonl`.
