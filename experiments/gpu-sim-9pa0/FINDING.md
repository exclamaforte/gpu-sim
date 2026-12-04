# gpu-sim-9pa0 -- FINDING: the declared uplink share is not visible to real NCCL through this harness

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
