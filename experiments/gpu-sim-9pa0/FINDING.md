# gpu-sim-9pa0 -- FINDING: the declared uplink share is not visible to real NCCL through this harness

> **STATUS, 2026-12-04 -- the tight design, and one RETRACTION.** The x1000 arms were re-run with a ring that
> cannot jam (10 iterations, `FAKEIB_RING_MB=1024`; per-pair demand 672 MiB). The plant still reads the 1:1 rate
> **TABLE** (0.1045 GB/s vs 1:1 0.0999, spread 0.0096), so the label is not driving the run; but the declared 2:1
> share is **not visible as time** -- the 2:1 arm is **14% FASTER**, the earlier **2.40 ratio was a full-ring
> flow-control artifact and is RETRACTED**, and the bead closes on its own third outcome: **instrument resolution
> insufficient; mechanism unverified in emulation**. Verdict in `metrics.json`:
> `rate_table_read_but_declared_cost_not_visible`. Sections 1-6 below predate the tight design and are kept as the
> record of what was believed; section 7 is the correction.

## The three outcomes this bead allowed, and which one fired

    ~2      the declaration is obeyed (2:1 costs ~2x a 1:1 leaf)          -- NOT what happened
    ~1      NCCL is not using the declared share (a FINDING)              -- THIS ONE
    >2.3    arbitration exceeds the model (the unmodelled queueing term)  -- not supported either

Measured, all append-only ring all-reduces over the interposer, 8 ranks, 16 MiB per message, 3 iterations,
one gpqueue job per arm:

| arm   | job                    | busbw (GB/s) | spread |
|-------|------------------------|--------------|--------|
| 1to1  | 20261204t010608-1b1a4a5a | 0.053      | 0.113  |
| 2to1  | 20261204t010639-45c8a5b9 | 0.103      | 0.107  |
| plant | 20261204t010655-07322b70 | 0.062      | 0.032  |

    1to1 / 2to1 = 0.515        (vg7i's model says 1.968 -- the ratio is not merely off, it is INVERTED)
    the plant (1:1 spec under a 2:1 label) = 0.062, i.e. it lands on the 1:1 arm, not on the 2:1 arm

## What that means

The BITE arm behaves correctly: the plant's table reproduces the 1:1 number, so the seam IS reading the spec
and the label is not what drives the run. What does not happen is the modelled COST: a 2:1 leaf is not slower
here, it is faster, and the absolute rates are three to four orders of magnitude below the modelled
1741.6 / 885.2 GB/s.

That is the second outcome, and it is a product finding, not a null result: the per-pair rate table reaches
the shim (the plant proves the table changes the behaviour), but at these message sizes the cost of the
declared share is swamped by the harness's own cost. The interposer is a user-space shared-memory transport
with a CPU-side proxy; the per-pair delay the model charges is microseconds per message, while the transport
itself costs milliseconds per iteration. The declaration is therefore real but NOT MEASURABLE at this scale
with this transport.

## NCCL's own topology: detected vs declared

NCCL's topology XML is BYTE-IDENTICAL for the two specs. Its schema has no leaf, no uplink and no ratio --
the rack layout survives as one NUMA node per rack and the leaf does not exist for its detector. So the rate
table is the only channel by which a declared oversubscription can reach a collective, which is exactly why
the harness (not NCCL) is what a future measurement must trust.

## What would measure the declaration

    * a transport whose own cost is comparable to the charged delay (real IB, or a pacing seam that sleeps
      the modelled time rather than a shared-memory copy), or
    * message sizes/iterations where the transport cost per byte stops dominating, and enough iterations for
      the 10-11% spread to shrink.

Neither is a change to this bead's harness: both are follow-ups, and the numbers above are what this
configuration actually produced. vg7i's 1.968x remains an ANALYTICAL result over the declared spec; this run
is the first time real NCCL was asked, and the answer is "not at this scale".

## 5. The ratio is UNMEASURABLE with the unscaled instrument, and that is a result about the simulator

PI device runs 2026-12-04 (2to1 `20261204t122709-2f727a44`, 1to1 `20261204t130525-2ec309a6`, plant
`20261204t130525-8e6f78cb`), all three arms at the same payload and iteration count:

| arm | mean | spread |
|---|---|---|
| 2:1 (declared) | 0.080 GB/s | 0.050 |
| 1:1 (declared) | 0.060 GB/s | 0.017 |
| plant (1:1 table under a 2:1 label) | 0.066 GB/s | — |

Measured ratio **1.33 with OVERLAPPING ranges**. The reason is quantitative: per-iteration cost is **87 ms at
1 MiB** and **210 ms at 16 MiB**, so the marginal rate is ~0.129 GB/s — **the emulation's speed**, not the wire's.
The entire 2:1-vs-1:1 effect at 16 MiB is **~9.3 µs against ~210 ms** of overhead: **4.4e-5 of the measured time**.
More iterations narrow the spread; they do not change that ratio. **1.33 is therefore NOT evidence that NCCL
ignores the declaration** — it is evidence that this instrument cannot see the declaration at these sizes.

## 6. The mechanism experiment: a DECLARED delay multiplier

`FAKEIB_DELAY_SCALE` (default 1.0 = the unscaled model, byte-for-byte) multiplies the modelled per-link delay, so
only the term that carries the declared rate is lifted above emulation overhead. At **×1000**, 16 MiB is
**18.6 ms at 900 GB/s vs 9.3 ms at 1800** — a factor-of-two separation above the ~200 ms of emulation.

Rules for any scaled run, and they are not optional:
* **absolute rates from a scaled run are SCALED and are not bandwidth.** Only the RATIO is claimed.
* the **plant must FAIL** to reproduce the scaled 2:1 time: its label says 2:1 while it reads the 1:1 table. If the
  plant reproduces the 2:1 time, then the multiplier or the per-pair routing is not being read and **every number
  from that run is worthless**.
* if the scaled arms still cannot separate, the bead closes as **"instrument resolution insufficient; mechanism
  unverified in emulation"** with these numbers. A filed negative result is worth more than a fourth attempt at
  the same wall.

## 7. The tight design (2026-12-04): the 2.40 is RETRACTED, and what is actually established

**The 3-iteration arms were flow-control bound.** Each rank posts 280 MiB per ordered pair over 3 iterations
(5.834*S per rank per iteration, from the arms' own counters), against `FAKEIB_RING_MB=256`. `ring_put()`
blocks and sleeps 1 ms per retry when the ring is full (`ibverbs_ring.inc:148-185`), so every arm jammed
(`ring.jammed: true` for all three in `metrics.json`). **That is flow control, not the declared share** -- and the counters can carry
only this much: `ring_stall_drops` is 0 in all three arms and there is no per-sender block count, so WHICH
senders blocked is not derivable from this capture. What is derivable: demand 280.0 MiB per pair exceeded the
256 MiB ring, all three arms jammed, and the resulting 2.414 exceeds the 1.744 per-WR arithmetic maximum, so it
cannot be the rate assignment.

**Re-run at the tight design:** 10 iterations, `FAKEIB_RING_MB=1024` (per-pair demand 672 MiB -- the ring holds
every byte a rank posts, and `ring.jammed` is false for all three arms), same payload, x1000.

| arm | job | busbw (GB/s) | spread | mean s/iter (derived) |
|---|---|---|---|---|
| 1to1 (declared) | `20261204t151820-bbcbf7cd` | 0.0999 | 0.020 | 0.293383 |
| plant (1:1 table, 2:1 label) | `20261204t150739-e543d73c` | 0.1045 | 0.0096 | 0.281148 |
| 2to1 (declared) | `20261204t150835-109a7cdf` | 0.1156 | 0.0086 | 0.253796 |

NOTE: `output.log` in this directory is the transcript of the UNSCALED 3-iteration capture
(`20261204t010608`), so its verdict line (`nccl_not_using_the_declared_uplink_share`) is **not** this record's
verdict -- the record's verdict is `metrics.json:verdict` and the tight arms above. It is kept as a transcript,
labelled here rather than rewritten.

These are the **derived means** (`uplink_arithmetic.arms[*].mean_elapsed_s_per_iter`), not rank 0: the
earlier table printed rank 0 (0.2953 / 0.2793 / 0.2527), which disagreed with the record's own means.

1. **The plant bites.** 0.1045 sits 4.6% from the 1:1 arm and 9.6% from the 2:1 arm, and mechanically its
   `spec_key`, counter bytes and per-WR charge are IDENTICAL to the 1:1 arm's (`tests/test_9pa0_rate_table.py`
   asserts the charge equality). The rate **table** reaches the ranks; the **label** does not drive the run. This
   claim survives the tighter design.
2. **The declared 2:1 share does not cost time on this instrument.** The 2:1 arm is **14% faster**
   (0.253796 vs 0.293383 s/iter, the derived means) -- the opposite sign to any declaration. The two
   1:1-table runs differ by the record's **4.17%** (`ratios.replicate_noise_1to1_table`, derived; the earlier
   "5.4%" was rank-0 arithmetic against a different denominator), so 14% is outside the replicate difference:
   a real property of the emulation, not of the wire.
3. **Why -- with the overlap factor MEASURED, not assumed.** The only independent bound is the one the
   arithmetic produces: with the slow senders' 403 WRs **serialized**, `makespan_bound_s` is **3.303 s/iter**
   (33.028 s over 10 iterations); for 1:1 it is 1.893 s/iter (18.933 s / 10). The measured 2:1 wall is
   **0.253796 s/iter**, **13.01x** below its serial bound. That factor is a measurement of the emulation, not a
   model input: `makespan / (iters x mean)` is the mean number of WRs in flight -- **13.01** for the 2:1 arm and
   **6.45** for 1:1 (`scaled.wrs_in_flight`). An earlier revision divided the serial bound by an **assumed**
   overlap of 14.4 to produce a "229 ms/iter overlapped bound" and then reported the measurement as "9% above"
   it: the measurement compared against itself through an underived factor, and that figure is **deleted**.
   There is therefore no predicted wire time to compare against; there is a serial bound the emulation beats by
   13x, and the measured overlap that explains by how much. What the bound cannot explain is the **sign**: at
   declared rates the 2:1 arm carries the LARGER wire term (1.744x per-WR, 1.186x byte-weighted) and measures
   **14% faster** (0.865). Candidate mechanism, still a hypothesis: later completions mean fewer poll iterations
   per unit time, i.e. less CPU contention.
4. **The scan arithmetic is part of the result.** The declared per-WR charge ratio for a halved pair is
   **1.744** (bandwidth 2x, latency identical: (2b/B+L)/(b/B+L)), the byte-weighted ring ratio is **1.186**, and
   the measured tight ratio is **0.864** -- the 2.414 measured value was 1.384x ABOVE the arithmetic maximum,
   which by itself said it could not be the declaration.
5. **What could resolve it, and the prediction.** Raise `FAKEIB_DELAY_SCALE` to ~3000 with the same ring and
   iteration count: the wire pipelines become ~390 ms (1:1) and ~690 ms (2:1), both above the ~0.28 s floor, and
   the model then predicts 1:1/2:1 = max(0.28,0.39)/max(0.28,0.69) ~ **0.57** (the 2:1 arm ~1.75x slower). If
   x3000 does not show that, the declared share is not reaching NCCL's pacing at all. That run was NOT made
   here: the human's steer was to re-run only the plant, and this record stops at what was measured.
6. **Never cite the 3-iteration table again.** The 2.40 and the 0.045 GB/s 2:1 value are in `metrics.json` only
   inside `scaled.retraction`, with the ring arithmetic that explains them.
