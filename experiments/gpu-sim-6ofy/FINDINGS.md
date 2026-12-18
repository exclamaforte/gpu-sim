# gpu-sim-6ofy: the launch residual, measured -- and the ruling implemented

**RESIDUAL := 1.184 us (the measured launch floor). The size table is deleted. The drains stay, labelled.**

**Headline, with the budget fact attached: 11 of 56 cells admit under the launch residual, and ZERO
of 56 are both admitted and within the 40 us budget.** The 11 are the 16 MiB cells at 45.024-48.064
us, i.e. over the budget; the 45 cheap cells (1-8 MiB, kernels 1.472-6.176 us) are under the budget
and below the floor. Admission and budget are currently disjoint on this corpus -- do not read 11/56
as "eleven cells pass the contract".

Every number below is a value in `metrics.json` in this directory (the prose-number rule of
gpu-sim-4u8 applied by hand: the lint only scans `results.md`/`report.md`, so nothing enforces it
here but a reviewer).

Cross-bead citations: `experiments/gpu-sim-8zqr/measure.py` and `build.py` (the estimator, the
empty-baseline binary, and now the constant), and `experiments/gpu-sim-qfgy/pair_20261206_after.jsonl`
@ `37142f698dc8` (the 56-cell corpus, copied field-for-field into `cells.json` with its sha256).

## 1. The definition, since none existed

**The launch residual of a cell is the empty-kernel launch floor at that cell's launch geometry --
the warm minimum over 20 event-timed single launches of an empty kernel body on (grid, block) after
20 warm launches -- taken at grid 1x1 x block 256 for the LAUNCH itself (no grid drain).**

It is not invented here -- it is the quantity this repo's measurement code already derives every row
from:

* `experiments/gpu-sim-8zqr/measure.py:34-47` -- `floor_ms()`: the warm minimum, with gpu-sim-mgxy's
  reasons for discarding the cold launches and for using the minimum rather than the median;
* `experiments/gpu-sim-8zqr/measure.py:99` -- `dispatch_us`, that floor, stored beside every row;
* `experiments/gpu-sim-8zqr/build.py:87-118` -- the empty-baseline binary: 20 warm launches, then 20
  event-timed single launches on the cell's own `(grid, block)`;
* `experiments/gpu-sim-8zqr/measure.py:RESIDUAL_US` -- the constant this bead measures and installs.

**Acceptance item (i) cannot be satisfied as written.** The bead asks for "the method that produced
the five existing points", cited by file:line. There is no such method on record: the table entered
main in `7f75f210` with no body text, no job id, no session floor and no fit (PI provenance check,
2026-12-06 19:23). Nothing can be cited for a route that was never written down. What is cited above
is the substitute, and it is the defensible one: the same artifact measures this quantity per cell on
every row it writes, so a "residual" that disagrees with it needs a reason, and there is none on
record.

## 2. What was measured

One queued job, **`20261206t234955-423de90d`**, NVIDIA GeForce RTX 5090, `nvcc -arch=sm_120 -O2`,
180 process runs = 5 sessions x 4 reps x 9 geometries, 300 trials per geometry, series interleaved
geometry-major so host drift spreads across the whole curve. Raw series: `rows_residual.jsonl`
(committed, sha256 in `metrics.json`). Per-session floors over the whole curve: 1.216, 1.216, 1.216,
1.216, 1.184 us -- a `2.7` percent spread across five independent passes, which is what makes these
floors rather than samples. The launch control (grid 1x1) is the minimum of each pass, and its
pooled floor is the constant the contract now carries.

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

The floor is a property of the LAUNCH GEOMETRY, not of the problem size, and above grid 1024 it is
a drain: every thread of the empty grid still has to be scheduled and retired, so `31.616` us at
65536 blocks is real work, not launch latency. That is why the constant is the grid-1x1 number and
the rest of the curve is a labelled comparison (section 4).

## 3. The five corpus residuals, and the table beside them

The corpus has exactly one `(grid, block)` per size (asserted in `cells.json`), so per-size and
per-cell floors are the same quantity here -- no nearest-key lookup is needed to use them.

| size | drain floor us | deleted table us | table / drain | drain threshold us | table threshold us |
|---|---|---|---|---|---|
| 1 MiB | 3.04 | 78.0 | 25.658 | 15.2 | 390.0 |
| 2 MiB | 4.928 | 78.0 | 15.828 | 24.64 | 390.0 |
| 4 MiB | 8.768 | 4.0 | 0.456 | 43.84 | 20.0 |
| 8 MiB | 16.384 | 4.0 | 0.244 | 81.92 | 20.0 |
| 16 MiB | 31.616 | 27.0 | 0.854 | 158.08 | 135.0 |

Three findings about the deleted table, in order of how much they cost:

1. **It is wrong in BOTH directions.** 25.658x too big at 1 MiB, 15.828x at 2 MiB -- and 0.456x and
   0.244x too SMALL at 4 and 8 MiB, where the corpus's cheap cells live. At 16 MiB it is 0.854x. A
   single "it is too big" correction would have been wrong.
2. **It is not monotone where the floor is monotone**: its values fall 78.0 -> 4.0 as the grid grows
   while the measured floor rises 1.6 -> 31.616. And no measured floor anywhere on the curve reaches
   its 78.0 us maximum.
3. **Its provenance is empty** (section 1), so there is nothing to check it against -- which is how a
   number 25.658x the measured floor sat under a contract for weeks.

**Independent-session cross-check.** The corpus's own rows (`pair_20261206_after.jsonl`, qfgy's
session `20261206t144146-490d27ec`) carry a per-cell `dispatch_us`, measured days of work away. It
agrees with this session's floors to a `0.0547` relative difference at worst (1 MiB: 3.216 vs 3.04),
so the quantity is reproducible across sessions and the disagreement with the table is a property of
the table, not of one night's host.

## 4. The ruling, implemented

PI ruling 2026-12-07: **RESIDUAL := the measured launch floor (1.184 us), the table is deleted, the
drains stay as a labelled comparison.** The three reasons, which are the reason this document leads
with the launch rather than with the drain:

1. **The drain double-counts and the launch does not.** `measure.py:87` already subtracts the empty
   floor from `kernel_us`; a threshold of `5 * drain` charges the same overhead twice, in the
   direction that suppresses admission -- which is the direction that hid this for weeks.
2. **The launch ties the independent row.** The launch residual admits 11/56, and so does deleting
   the residual term entirely. Two different constructions agreeing on the same population is the
   strongest internal check available here.
3. **It is the quantity the name says.** 1.184 us over five sessions with a `2.7` percent spread is
   a measurement; 78.0 us was never anything.

What this commit changes, exactly:

* `experiments/gpu-sim-8zqr/measure.py`: the `RESIDUAL` table and its nearest-KEY lookup are gone;
  `RESIDUAL_US = 1.184` stands in their place, with the provenance (job id, five session floors,
  spread) in the comment. `nearest_residual(n)` is kept under its old name for the artifacts that
  import it, and returns the constant for every `n` -- **the size argument no longer selects
  anything**, which was the defect.
* `experiments/gpu-sim-6ofy/superseded_table.json`: the deleted values, pinned with the commit they
  stood at, so the BEFORE row of section 5 stays reproducible after the deletion. Nothing else reads
  it.
* `metrics.json` carries the drains as `drains.floor_us_by_size` with the note that **a per-geometry
  floor is the DRAIN and must not be added to a kernel time that already had it subtracted.**
* `RESIDUAL_US` is bound to this measurement in both directions: `gen_metrics.py` refuses to write the
  record if the constant differs from the launch floor in the committed rows, and
  `tests/test_6ofy_residual_floor.py` asserts the same equality, plus the absence of any size table.

## 5. Admission, re-derived at the 40 us budget

Rule unchanged from the contract: `kernel_us > 0 and not grid_capped and kernel_us >=
5*max(within_sigma_us, residual_us)`. Corpus: the 56 cells pinned in `cells.json`, whose own
`within_sigma_us` is 1.281 (cells' `within_std_us` = 1.280966 us; a SIGMA, not a threshold). The
published re-derivation (5.0 us -> 19/56, 6.405 us -> 11/56, 78.0 us -> 0/56) reproduces from the
pinned copy, which is what makes these rows a continuation of the PI's arithmetic rather than a new
corpus.

| row | residual used | threshold range us | admitted | admitted within 40 us |
|---|---|---|---|---|
| BEFORE | the deleted table, pinned (unit-correct) | 20.0 - 390.0 | 0/56 | 0 |
| AFTER THE RULING | `RESIDUAL_US` = 1.184 | 6.405 | 11/56 | 0 |
| DRAIN COMPARISON | the per-geometry empty floor (NOT the contract) | 15.2 - 158.08 | 0/56 | 0 |
| REFERENCE | no residual term (5*within_sigma_us only) | 6.405 | 11/56 | 0 |

**Field naming and the binding term (gpu-sim-zu6u).** `within_us` is renamed `within_sigma_us` with
its population (the 56-cell corpus, one session) and unit (us). `session_floor_us_by_session` is
renamed `session_launch_floor_us_by_session`: its values are warm-minimum empty-launch FLOORS, not
sigmas (`session_sigma_us_by_session` is `null` with a note because `rows_residual.jsonl` has no
pooled per-session sigma). The binding term is a property of the population, derived in the record's
`consumers` mechanism rather than asserted: qfgy's pair AFTER limb sigma 1.280966 us > residual
1.184 us, so the residual does not bind and its threshold is 6.404832 us (11/56); qfgy's artifact
corpus sigma 1.04375 us < 1.184 us, so THERE THE RESIDUAL BINDS and the threshold is the constant
5.92 us = 5 x 1.184 us (1/56 either way); the BEFORE limb has no pooled sigma (`null` + note).

Two things follow:

* **The bead's premise about the 1-2 MiB cells does not hold.** Those 23 cells were not decided by
  the table: at 1 MiB their kernels are 1.472-3.104 us against a measured drain threshold of 15.2 us,
  and at 2 MiB 2.048-3.168 us against 24.64 us. The table made them fail by a larger factor; it did
  not decide them.
* **The 40 us budget admits nothing in any row.** The 11 cells that admit under the launch residual
  are all at 16 MiB, with kernels 45.024-48.064 us -- above the budget. The 45 in-budget cells are all
  below the 6.405 us floor.


## 6. Consumers: nothing outside the code under test moves now -- and hundreds of cells would move if re-derived

A change to a shared constant that moves other artifacts' numbers without saying so is the offence
this bead was filed against, so the record carries the announcement: `metrics.json:consumers`, and
`consumers.json` beside it, generated from the tree by `scan_consumers.py`. **`moves_now_count` is 1
-- the only file whose committed numbers this commit changes is `experiments/gpu-sim-8zqr/measure.py`
itself.** `residual lines` and `call sites` are counted, not judged.

**Read the last three columns as WHAT WOULD MOVE IF RE-DERIVED, not as the artifacts' current
numbers.** Nothing below already reports the right-hand side: `u5r4` does not report 0 today, and
`1jf` does not report 400. And there is deliberately **no total**: the populations are different
quantities -- `rows` in one artifact, `cells` in another, `gate_decision` calls in a third -- and adding
them would be the counts-must-name-their-unit defect in its purest form.

| consumer | how it sees the residual | residual lines | call sites | population (its own unit) | usable NOW | IF RE-DERIVED at 1.184 (would move, not current) | cells that would flip |
|---|---|---|---|---|---|---|---|
| `experiments/gpu-sim-8zqr/measure.py` | IS the constant | 10 | 4 | - | - | - | - |
| `experiments/gpu-sim-1jf/compute_metrics.py` | own private table | 6 | 2 | rows, n=807 | 673 | 400 | 273 |
| `experiments/gpu-sim-8zqr/parse_powered.py` | own private table | 5 | 2 | rows, n=539 | 430 | 289 | 141 |
| `experiments/gpu-sim-bk9/compute_metrics.py` | own private table | 3 | 0 | cells, n=25 | 8 | 4 | 4 |
| `experiments/gpu-sim-nlgf/measure_power.py` | own private table | 6 | 2 | rows, n=168 | 39 | 33 | 6 |
| `experiments/gpu-sim-4r9k/gen_ac3.py` | imports measure.py (live nearest_residual) | 6 | 3 | gate_decision calls, n=24 | 20 | 20 | 0 |
| `experiments/gpu-sim-4r9k/run.sh` | imports measure.py | 8 | 2 | gate_decision calls, n=24 | 20 | 20 | 0 |
| `experiments/gpu-sim-4r9k/gen_decision_table.py` | imports measure.py (live nearest_residual) | 14 | 6 | gate_decision calls, n=24 | 20 | 20 | 0 |
| `experiments/gpu-sim-21no/gen_metrics.py` | probes measure.py for robust_sigma_us only | 3 | 0 | - | - | - | - |
| `experiments/gpu-sim-u5r4/analyze.py (measured_rows.jsonl)` | reads row['residual_us'] | 1 | 0 | rows, n=80 | 23 | 0 | 23 |
| `experiments/gpu-sim-u5r4/analyze.py (measured_rows_sizescale.jsonl)` | reads row['residual_us'] | 1 | 0 | rows, n=56 | 43 | 16 | 27 |
| `experiments/gpu-sim-u5r4/analyze.py (measured_rows_v2.jsonl)` | reads row['residual_us'] | 1 | 0 | rows, n=80 | 26 | 21 | 5 |
| `experiments/gpu-sim-4r9k/measure_gemm.sh` | runs measure.py as a CLI | 0 | 0 | - | - | - | - |
| `experiments/gpu-sim-5uu9/measure_13th.sh` | runs measure.py as a CLI | 0 | 0 | - | - | - | - |
| `experiments/gpu-sim-5uu9/measure_power.sh` | runs measure.py as a CLI | 0 | 0 | - | - | - | - |
| `experiments/gpu-sim-q9zk/run.sh` | runs measure.py as a CLI | 0 | 0 | - | - | - | - |
| `experiments/gpu-sim-u5r4/measure_all.sh` | runs measure.py as a CLI | 0 | 0 | - | - | - | - |
| `experiments/gpu-sim-u5r4/measure_holdgrid.sh` | runs measure.py as a CLI | 0 | 0 | - | - | - | - |
| `experiments/gpu-sim-u5r4/measure_sizescale.sh` | runs measure.py as a CLI | 0 | 0 | - | - | - | - |
| `experiments/gpu-sim-u5r4/measure_v2.sh` | runs measure.py as a CLI | 0 | 0 | - | - | - | - |
| `experiments/gpu-sim-u2o.6.1.1/bisect_run_kernel.py` | nothing | 0 | 0 | - | - | - | - |
| `experiments/gpu-sim-u2o.6.1.1/verify_harness.py` | nothing | 0 | 0 | - | - | - | - |
| `experiments/gpu-sim-u2o.6.6.3/preflight_static.py` | nothing | 0 | 0 | - | - | - | - |
| `experiments/gpu-sim-u2o.6.6/dose_analyze.py` | nothing | 0 | 0 | - | - | - | - |

What that says, stated carefully: re-deriving at the measured 1.184 us changes the verdict for
hundreds of cells across six artifacts, including u5r4's `23 -> 0` -- **one artifact's entire
admission record rests on the deleted constant**. The constant was not a stale detail in one file; it
was load-bearing for the repo's published numbers, and that is exactly why nobody noticed: every
artifact agreed with every other artifact because they all carried the same five numbers.

**The follow-ups that make these numbers actually move, and the reason this column is not work already
done:** `gpu-sim-gzct` re-points the four private copies (1jf, 8zqr/parse_powered, bk9, nlgf) at the
one measured constant, and `gpu-sim-fl42` stops `4r9k` computing admission from a STORED
`residual_us` column. Until those land, the right-hand column is a consequence report, not a change.

**The PI's file-by-file measurement, reproduced here because it is the reason this section is short.**
Five files reference measure.py: the four `u2o.6.*` files score `0` residual lines (they use the
module's other helpers), and `experiments/gpu-sim-4r9k/gen_ac3.py` imports `nearest_residual` at
line 12 and never calls it -- `0` call sites, and its threshold functions read the STORED
`residual_us` column. So no artifact outside this bead changes its numbers.

**Update after gpu-sim-fl42:** `gpu-sim-fl42` has now fixed `4r9k`: `gen_ac3.py`'s dead import is gone
(`new_usable` calls `nearest_residual(size)`), the rewritten `gen_decision_table.py` re-derives every live
threshold/admission, and `measured_gemm.jsonl` carries no stored `residual_us` (the old columns are
labelled `*_provenance_only`). The 4r9k entries in `consumers.json` / `metrics.json` were regenerated
(`scan_consumers.py --write`, `run.sh --measure`): live 20/24, re-derived at 1.184 = 20, zero flips;
the superseded deleted-table 24/24 remains labelled BEFORE in `experiments/gpu-sim-fl42/`.

**Counts corrected twice, both times against the grease of a filename grep.** The PI's first count was
"nine importers and five private copies", its correction was "three private copies" (1jf,
8zqr/parse_powered, nlgf), and the objective count is FOUR: `experiments/gpu-sim-bk9/compute_metrics.py`
line 8 defines `RESIDUAL_661` with the same five numbers (used at line 78, default `0.027`), which its
own record names as `residual_661_us` in `threshold_inputs`. gzct's title now says four. The counts in
this section are counted fields in the artifact, which is the available answer to a count that drifted
twice in an hour.

The section is a CHECK, not a snapshot: `scan_consumers.py --check` (and a test) re-derives every
verdict from the consumer's own committed rows, so a consumer's code or rows changing fails this
artifact until the section is regenerated with `python3 experiments/gpu-sim-6ofy/scan_consumers.py
--write`. Each recomputation also reports `rule_reproduces_stored` -- whether the consumer's own stored
verdicts are reachable from its own columns -- and it is True for all six row sources, which is what
makes the right-hand column trustworthy rather than a rule invented here.

## 7. Where ptr5 actually lives now

The corpus is bimodal and the two halves fail for opposite reasons: the 45 cheap cells (1-8 MiB,
kernels 1.472-6.176 us) are **under** budget and **below** the floor; the 11 expensive cells are
**over** budget and **above** it. No multiplier can fix the expensive ones -- they are already too
expensive.

So the multiplier's job is to lift the CHEAP cells to the floor while staying under 40 us. At the
measured `1.298` us/pass (gpu-sim-21no) and K=16, the multiplication costs `20.768` us and a 2 us
cell totals `22.768` us: above the 6.405 us floor and inside the 40 us budget. That is a corpus
change, not a budget change, and it is what ptr5 should measure next. It is recorded as
`ptr5_next.projection` -- a PROJECTION on named inputs, not a measurement of this session.

## 8. The correction to the PI's 23:36 ruling, as arithmetic

The PI accepted this correction on the bead, and the narrowed form is what survives:

* The original conclusion was that the 0/56 headline "appears ONLY when the floor is built from
  RESIDUAL_MS = 78.0 us". That is not what the measurement shows: 0/56 appears at 78.0 us, at every
  measured drain threshold (15.2, 24.64, 43.84, 81.92, 158.08 us), and at the fact that 45 of 56
  cells sit below 5x their own session sigma.
* What the reversal established, and still stands: the headline 11/56 is what this corpus admits at
  the floor its own session measured (6.405 us), and the 0/56 that stood as the record's headline was
  produced by a number 13x larger than any measured launch. The table was not merely too big: it was
  wrong in both directions and non-monotone where the floor is monotone.
* For ptr5: 43/56 requires 32 cells to cross 6.405 us, which is now independent of any residual
  choice -- every launch-scale residual lands the bar in the same place.

## 9. What this record does not establish, and one collision to name

Not established: the block-size dependence of the floor (all corpus cells use block 256; 8zqr's corpus
uses smaller blocks, which is why its whole dispatch column sits at or near the pure-launch control);
any second device; any non-empty kernel body.

**Collision to name for the PI:** gpu-sim-qfgy's branch pins `nearest_residual(262144) == 78.0` and
`threshold_us == 390.0` as its unit-fix regression arms, and its headline is "0/56 under the
unit-correct contract". Deleting the table changes both: those arms become assertions about a
constant that no longer exists, and its 0/56 becomes 11/56 under the launch residual. That branch
needs its arms and its headline reworked against this constant when it rebases; it is not something
this bead can do from a different worktree, and it is not a defect in its finding (the unit fix was
real and necessary -- it exposed the value).

## 10. Reproduce

```
bash experiments/gpu-sim-6ofy/run.sh --verify     # CPU: metrics.json must equal what the rows derive
bash experiments/gpu-sim-6ofy/run.sh --measure    # the declared measuring mode (rewrites metrics.json)
python3 -m pytest tests/test_6ofy_residual_floor.py -q
```

The device path is `device_run.sh` through `scripts/gpu_run.sh` (job id above); it rebuilds the nine
empty-launch binaries with `nvcc` and rewrites `rows_residual.jsonl`.

**The pre-submit gate has not been run for this record, and the record says so**: `metrics.json`'s
`gate` field declares none, with the reason (the host's fs-metadata headroom guard is red, so a run
would be deferred at best and an ENOSPC risk mid-suite). Nothing here depends on a gate having run --
but nothing here has been graded by one either, and this artifact should not be merged before one
does.
