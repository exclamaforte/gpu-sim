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
`GPUSIM_WIRE_ACCOUNTING=1` the shim appends `{rank, wire_charge_calls, wire_charged_ns, wire_bw_ps, wire_lat_ps}` to
`GPUSIM_WIRE_ACCOUNTING_OUT` from its destructor -- its **own** file, never the counters JSON.  `wire_charged_ns` is the
integer charge the transfer waits on; `wire_bw_ps`/`wire_lat_ps` are the UNROUNDED terms in picoseconds, which
is what makes the account a pure function of the rate table (see the bias section below) -- so with the
flag absent every existing output is byte-for-byte unchanged (ffcc/tbc7 rule).

## Measured (all declared-ratio arms at DEFAULT scale 1.0)

This table is DERIVED from `raw/*.jsonl` by `gen_metrics.py`; `metrics.json` is its output and `--check` re-derives it.

| arm | job | bw_ps (all 8 ranks) | lat_ps | ratio_bw to 1:1 | ratio_lat |
|---|---|---|---|---|---|
| 1:1 | `20261206t054717-9e73af22` | 27,021,066,240 | 27,417,600,000 | 1.000000 | 1.000000 |
| 2:1 | `20261206t054717-9e73af22` | 33,776,332,800 | 27,417,600,000 | **1.250000** | 1.000000 |
| 4:1 | `20261206t054717-9e73af22` | 47,286,865,920 | 27,417,600,000 | **1.750000** | 1.000000 |
| 1:1 LABELLED 4:1 (plant) | `20261206t080507-9feb1fe8` | 27,021,066,240 | 27,417,600,000 | 1.000000 | 1.000000 |

The charge counts are identical between the arms (22,848 each), so the ratio is a ratio of rates, not of
work.  The ns totals (54,432,896 at 1:1, 61,187,280 at 2:1 -- ratio **1.124086**) are the BEHAVIOUR path and
are unchanged by the instrumentation work; the response curve above is the account's own quantity, where the
bandwidth term carries the declared share exactly.

**ratio_lat is 1.000000 in every declared-ratio arm because lat_ps is the same integer, 27,417,600,000:**
latency is share-independent, and `gen_metrics.py` FAILS TO BUILD if the arms ever disagree rather than
printing the sentence over captures that contradict it.

## The plant bites, and a label change cannot

The plant keeps the 1:1 rate table while the label says 4:1, and it reproduces the 1:1 charge EXACTLY --
27,021,066,240 ps of bandwidth term and 54,432,896 ns of charge, identical to the picosecond.  The accounting
is a function of the link table alone (it reads no label anywhere), so a label-only change cannot move it.
The complement is the measured response: editing the DECLARATION from 2:1 to 4:1 moves ratio_bw from 1.250000
to 1.750000 through the same rate-table path, which is what `ARM=4to1` now exercises from the repo.

## The instrument had a bias, and it was measured rather than assumed

`model_wire_ns_peer()` truncates twice per charge, and truncation does NOT scale: the ns sums were not linear
under `FAKEIB_DELAY_SCALE` (0.499860 where an exact account gives 0.500000), and the 2:1/1:1 ratio moved
1.124086 -> 1.124181 between scale 1.0 and 0.5.  The mechanism was confirmed by a prediction it could have
failed -- at scale 2.0 the ns account exceeded 2x its scale-1.0 value by +2240 and +5488 ns, inside the
[0, 2N] band that only per-charge truncation predicts; a fixed additive cost would have had the opposite sign.
The BEHAVIOUR keeps the integer charge; the ACCOUNT accumulates the unrounded terms in picoseconds, so the
residual is 0.5 ps per term (1000x smaller than the 0.5 ns it replaced) and linearity is 0.500000000 exactly.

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

## Why landed lines moved, and the lands that added them

The accounting is a change to code that other beads landed, so four lines that
`check_deletes_landed --strict` traces to an earlier land were replaced rather than
kept. Each replacement keeps the landed behaviour and adds the instrument beside it;
the commit that carries this section names all of them, so the guard can tie the
deletion to the land that introduced the line instead of taking a path as evidence:

* `ibverbs_shim.c`, the `model_wire_ns_peer` signature line (land e918984ab368) --
  the function is split into `model_wire_ns_peer_parts`, so the account can carry
  the UNROUNDED bandwidth and latency terms while `model_wire_ns_peer` keeps
  returning the same integer the transfer waits on.
* `ibverbs_shim.c`, the truncated return expression (land d7942e97060c) -- it is now
  `(uint64_t)bw + (uint64_t)lat`, the same value with the same two truncations, and
  the unrounded terms go to the picosecond accumulators.
* `9pa0/run.sh`, the `plant)` ARM case (land e918984ab368) -- the case gains `4to1`
  so the DECLARED share can vary from the repo; the label-only control it used to be
  is still there and is what the record calls `plant_label_only_4to1`.
* `9pa0/specs.py`, the two-arm `SPECS` return (land e918984ab368) -- it gains
  `four_to_one()`, and the reachable set is noted beside it: a 4-port leaf declares an
  INTEGER uplink count, so 8:3 is not expressible at 8 ranks; 4:1 is, and it separates
  further (1.75 against 1.4167 on the 1.2500 reference).
