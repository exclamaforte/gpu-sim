# gpu-sim-n7tp: the wire term, measured directly

9pa0 closed with a negative: total-time throughput cannot resolve the declared 2:1 share. At 16 MiB the
wire term is **4.4e-5** of the measured per-iteration time (9 ms of wire against ~210 ms of fixed cost), and
the sign of the 2:1 difference even comes out inverted (2:1 measured 14% FASTER, with 13.01 WRs in flight
against 6.45 -- measured, not assumed). That negative is about the INSTRUMENT, not the product.

This bead makes the wire term a measured quantity instead of an inferred residual.

## What was built

`experiments/gpu-sim-7q3w.3/ibverbs_shim.c`: inside the send loop, the accounting accumulates **the very
`charge_ns` that `model_wire_ns_peer()` returns and that the transfer then waits on**, per rank. There is no
second copy of the arithmetic: the value added is the value applied (vg7i rule). With
`GPUSIM_WIRE_ACCOUNTING=1` the shim appends `{rank, wire_charge_calls, wire_charged_ns}` to
`GPUSIM_WIRE_ACCOUNTING_OUT` from its destructor -- its **own** file, never the counters JSON, so with the
flag absent every existing output is byte-for-byte unchanged (ffcc/tbc7 rule).

## Measured (DEFAULT scale 1.0 -- no FAKEIB_DELAY_SCALE)

| arm | job | accounted wire ns (all 8 ranks) | ratio to 1:1 |
|---|---|---|---|
| 1:1 | `20261205t060825-1babfef1` | 54,432,896 | 1.000000 |
| 2:1 | `20261205t060845-975e010e` | 61,187,280 | **1.124086** |
| 2:1 with the declared share PLANTED to 4:1 | `20261205t060953-3ec6e163` | 74,699,296 | **1.372319** |

The charge counts are identical between the arms (22,848 each), so the ratio is a ratio of rates, not of
work. The excess sits exactly where the ring crosses the slow leaf: ranks **3 and 7** charge 10,180,352 ns
in the 2:1 arm against 6,804,112 ns for every other rank, and in the plant they charge 16,933,504 ns.

## The plant bites, and a label change cannot

Editing the DECLARED share (1 uplink instead of 2, i.e. 4:1 instead of 2:1) and re-running the same rate
table path moves the accounted ratio from 1.124086 to 1.372319. The accounting is a function of the link
table alone -- it reads no label anywhere -- so a label-only change cannot move it; 9pa0's plant measured
that direction (SPEC_KEY=1to1 with ARM_LABEL=2to1 reads the 1:1 numbers).

## What is NOT claimed

The model's **1.968** is a 256 MiB POINT-TO-POINT time ratio; this is an 8-rank ring. The accounted ring
ratio is 1.124086, **42.9% below** 1.968 -- reported as a different measurement, not reconciled to it. The
ring's own predictions are 1.744446 (per-WR, halved pair) and 1.186111 (byte-weighted); the accounted value
sits 5.2% below the byte-weighted one because the charge carries a rate-INDEPENDENT latency term per WR,
which dilutes any rate ratio toward 1.0 -- so the latency-free prediction is an upper bound, not an
equality. Accounted wire time is a **SIMULATOR quantity**: it is what the model charges, not wall clock and
not bandwidth.

## Instrument resolution, so nobody rebuilds the failed one

Do not use total-time throughput for this question. The floor is the EMULATION (shim launch, fake-runtime
work, NCCL iteration overhead), not the wire; no payload or iteration count lifts the share above it. The
measured numbers are in `metrics.json:instrument_resolution`.
