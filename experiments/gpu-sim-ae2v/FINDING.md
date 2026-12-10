# gpu-sim-ae2v -- A6 SUSPENDED: not measurable as designed (the enforcement is the suspect)

A6 from gpu-sim-7q3w.4, deferred on 2026-11-22:

> timing is the model's: doubling the per-NIC line rate in D1 halves the measured
> all_reduce time within a stated tolerance (ASSERT THE RATIO); and the measured
> step time equals the fabric-calendar prediction within tolerance, not wall-clock.

This artifact measures the claim and cannot confirm it: on this code the two
halves of A6 are mutually exclusive, and the reason is in the enforcement path.
**A6 is suspended, not rescoped.  No ratio-0.5 claim is made for A6.**

The setup: an 8-rank allreduce through fake NCCL over a one-rank-per-node NIC
ring built from D1 (`specs/b300_8x8.json`), payload `50,438,144 B` (the
12.6M-param DDP gradient bucket, float32).  The two D1 variants are identical
except `nodes[].nics[].line_rate_gbps` and `nodes[].nics[].bw_gbs`, which are
exactly 2x in the doubled variant (128 leaves changed, asserted by `spec.py`;
shas in `metrics.json`).  The step here is the allreduce alone: GPU arithmetic
is not modelled (the real device is ONE GPU, not B300-like), and host overhead
is reported separately.

## Both numbers

| run | predicted_s (analytical ring) | enforced_s (fabric calendar) | delta |
|---|---|---|---|
| base, 800 Gb/s per NIC | 0.001775335 | 0.004775064 | 168.97% |
| doubled, 1600 Gb/s per NIC | 0.000892668 | 0.003892532 | 336.06% |
| **ratio (doubled / base)** | **0.5028** | **0.8152** | |

`predicted_s` is `fg_nccl_predict`'s analytical ring price from D1's line rate
and hop latency; `enforced_s` is the fabric calendar's own `busy_until`
measurement.  Both are printed next to each other in the trace, and
`check.py` recomputes the analytical ring formula independently
(`2*(n-1)*(alpha + (S/n)/B)`, per-step latency) and agrees with `predicted_s`
to <1%.

So:

- the analytical model halves when D1's line rate doubles (0.5028) -- but that
  is the model's price, not a measured confirmation of A6;
- the measured (enforced) calendar time does **not** halve (0.8152) and is
  168.97% / 336.06% above the prediction.  The legacy path
  (`GPUSIM_NCCL_LEGACY_TABLE=1`) makes pred==enforced to 0.006%, but that is
  the **tell, not the evidence**: both paths charge the same per-packet latency
  term.  Agreement between two copies of the same suspect term is not a
  measurement.

## Why: 602 latency charges (14 hops x 43 packets), stop-and-wait

The enforcement loop is `src/fakegpu_nccl.c:929-947`:

    int _nhops = (nr > 1) ? 2 * (nr - 1) : 1;                     /* :929 */
    int _P = ceil(_chunk * bytes / FG_FAB_MAX_PAYLOAD);           /* :931-935 */
    for (int _h = 0; _h < _nhops * _P; _h++) {                    /* :939-942 */
        fg_fab_transfer_ex(f, 0, _per, bw, lat, ...);             /* :944 */
    }

For nrank 8 and this payload: `_nhops = 14`, `_P = 43` (1 MiB packets), so the
loop makes `14 * 43 = 602` transfers and every one of them passes `lat` (5 us).
Each packet completes its 14 hops before the next packet starts (the loop is
sequential -- stop-and-wait, no store-and-forward overlap).  The latency floor
is therefore

    14 * 43 * 5 us = 3.01 ms  for 50.44 MB  ->  ~16.8 GB/s

and that floor is why the enforced time cannot halve: doubling the line rate
shrinks the bytes/rate part, but 3.01 ms of packet latency stays.  The
analytical model pays the 5 us once per ring step (70 us total), so its
bandwidth term dominates and it halves.  Bytes are right in both paths; the
latency is _P-fold too large in the enforcement.

## The honest split

- **modelled**: the fabric time -- `predicted_s` (analytic from D1's topology
  and line rate) and `enforced_s` (the calendar's own per-link reservations);
- **measured, not modelled**: `host_overhead_s` = wall clock minus enforced,
  ~0.18-0.20 s here: the fake data path and process overhead.  It is not B300
  arithmetic and is not claimed as such;
- **not modelled**: GPU compute.  The real device is one GPU; only the fabric
  time is the simulation's.

## Reproduce

    bash experiments/gpu-sim-ae2v/run.sh     # CPU only; writes metrics.json, job.json

`run.sh` builds the libs, writes the two D1 variants, runs the four allreduce
cases (base/doubled x analytical/legacy), and `check.py` asserts the spec diff,
the independent ring formula, the analytical halving, and the legacy
agreement, then records the A6 verdict as SUSPENDED with the mechanism and
both numbers.

## What is not claimed / what comes next

- No B300 compute time, no kernel, no real InfiniBand/NCCL data path.
- No claim that the enforced calendar is the right time: the per-packet
  latency and the stop-and-wait sequencing are the suspects.
- The fix (pipeline the enforcement, reserve per hop, and reconcile the
  absolute price -- the analytical 1.775 ms implies 3.5*S for a 1.75*S
  algorithm) is gpu-sim-gj6k, together with the retroactive audit of landed
  results that read absolute time from this path.
