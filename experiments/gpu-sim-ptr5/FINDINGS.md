# gpu-sim-ptr5: what `--passes K` is, and what it is not

## The measurement this exists to make

The 56-cell corpus is bimodal in a way no multiplier was designed for. The 45 light cells run
1.472-6.18 us of kernel against a measured launch floor of 1.184 us and a session floor near
6.4 us, so their timed region cannot be separated from a launch; the 11 heavy cells (16 MiB) run
45.024-48.064 us, separable but above the 40 us budget. Admission and budget are therefore disjoint:
11/56 admitted and 0/56 both.

`--passes K` makes a cell do K times the work **inside the same timed event pair**, so the timed
region is one warm region rather than K separately-timed launches that would re-measure launch
overhead K times. That is the whole purpose: turn "a launch plus a little work" into "enough work to
be separable from a launch" without changing what is being measured.

## The definition, exactly

* the launcher launches the kernel **K times between one `cudaEventRecord(start)` and one
  `cudaEventRecord(stop)`**. The driver already emitted that loop (`epic_u2o/kernel_driver.py`,
  `synthesize(spec, k=…)`), so this bead's mode is a **build parameter**, not a second timing path:
  `build.py --passes K` compiles it in and records `passes: K` in the manifest.
* a row gains **`passes`, `kernel_us_total`, `kernel_us_per_pass`**. `kernel_us` keeps its old
  meaning -- the timed kernel time of the row -- so a K=1 row is byte-identical to what it was
  before this mode existed, and old rows stay comparable.
* `time_ms` keeps the driver's existing meaning (**per launch** when K>1; gpu-sim-8yb4 divides by K
  in the driver and documents that). The **timed total** is added beside it as `time_ms_total`,
  because the total is what the event pair actually measured, and a reader should not have to
  multiply by K to recover it.
* `measure.py --passes K` can only **confirm** the manifest: K is compiled into the launcher, so a
  row can never claim a K it was not measured at. A mismatch, a mixed-K manifest, or a K>1 trial line
  without `time_ms_total` is refused with a message naming the file.

## The two comparisons, and the one mistake they are shaped to prevent

**The floor is compared with the TIMED TOTAL. The budget is compared with the same total.**

K makes work separable from a launch; it does **not** divide the floor. If either comparison used the
per-pass figure, a cell could be admitted (or fit the budget) simply by doing more passes -- which is
the arithmetic equivalent of measuring launches instead of work. This is asserted directly: a 16-pass
cell timed at 20 us is admitted against a 5.92 us floor even though one pass is far below it, and a
16-pass cell timed at 5 us is refused even though one pass is even further below it.

## The arms, and what is measured versus predicted

| arm | predicted total at 1.298 us/pass | floor 5 * 1.184 = 5.92 us | 40 us budget |
|---|---|---|---|
| K=16 | 20.768 us | above | inside, 19.232 us spare |
| K=30 | 38.94 us | above | inside, 1.06 us spare |
| K=32 | 41.536 us | above | **over by 1.536 us** |

`1.298 us/pass` is gpu-sim-21no's measurement at 16 MiB. **These are predictions, not measurements.**
The device arms have not run: they need one quiet session so the floor is that session's own, and the
host has been carrying a fleet of foreign suites. A jitter-sensitive quantity measured on a thrashing
box is how a clean result becomes an unmeasurable one.

## Falsifiers, stated before the run

1. if per-pass cost at 1-8 MiB is **> 40/K us**, the cheap cells cannot be lifted inside the budget by
   that K, and the budget is the binding constraint after all;
2. if `kernel_us_total/K` is **materially below 1.298**, the per-pass figure measured at 16 MiB does
   not transfer, and the arm's cost model is wrong -- which is itself the finding, because the
   corpus's cost model assumes it;
3. if the **16 MiB cells cannot come inside 40 us at any K >= 1**, the corpus must drop or re-size
   them, and no multiplier fixes the budget.

## The arms that exist now (no device)

`tests/test_ptr5_passes_mode.py`, 9 tests, all CPU-only: the generated source has the K-loop strictly
between the two event records and one pair per trial (not one pair per pass); `time_ms_total` is
emitted beside the per-pass `time_ms` and both come from the same elapsed value; a K=1 source has no
K-loop and no total field; the row gains the three fields with `kernel_us_total == kernel_us`; a
`passes=0` spec is refused; the floor comparison admits a 16-pass 20 us cell and refuses a 16-pass
5 us cell; the budget verdict is computed on the total and returns 20.768/38.94 inside and 41.536
outside; the 1.298 x K predictions reproduce; and a `--passes` flag that disagrees with the manifest
is refused, as is a manifest that mixes K.

## What is not claimed

No admission number and no `m`: the arms have not run, and an admission number is a property of a
named corpus and a named session's floor. Nothing about the device: 1.298 us/pass was measured at
16 MiB, where every pass moves real data; a 1 KiB cell with 30 passes moves 30 KiB and its per-pass
cost is very likely lower.
