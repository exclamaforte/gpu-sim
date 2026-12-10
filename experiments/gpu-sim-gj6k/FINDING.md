# gpu-sim-gj6k -- the fabric-calendar enforcement is pipelined: the ring can see a doubled line rate

## The bug (established by gpu-sim-ae2v)

The enforcement loop in `src/fakegpu_nccl.c` split a ring phase into
`_P = ceil(chunk(n)*S / 1 MiB)` fabric transfers and charged the hop latency
in **every** call:

    _nhops = 2(n-1) = 14, _P = 43 at 8 ranks x 50.4 MB
    14 * 43 = 602 fg_fab_transfer_ex(... lat ...) calls

Each packet's 14 hops were also completed before the next packet started (the
loop is sequential), so an 8-node ring paid 602 latencies instead of 14 and was
capped at `50.44 MB / (602 * 5 us) = 16.8 GB/s`.  Doubling D1's per-NIC line
rate could not halve the allreduce: the measured ratio was 0.815, not ~0.5
(ae2v, A6 suspended).

## The fix

A ring phase (reduce-scatter, allgather) is one contiguous stream on the
bottleneck link: **one latency + steps*per-step/bw**.  `fg_fab_transfer_ex` has
no 1 MiB cap on the priced length (the cap is the message-slot size), so each
phase is reserved as one window:

    int _steps = nr - 1;
    size_t _per_step = bytes / nr;
    size_t _phase_bytes = _per_step * _steps;
    for (int _phase = 0; _phase < 2; _phase++)
        fg_fab_transfer_ex(f, 0, _phase_bytes, bw, lat, ...);

14 latency charges become 2, and the bandwidth term is the whole phase
traffic (1.75*S per rank), not one packet at a time.

## Measured, before and after (same 8-rank NIC ring, same payload)

`experiments/gpu-sim-gj6k/metrics.json` (produced by `measure.py`: before =
the tracked mutation restores the per-packet loop and rebuilds; after = this
tree):

| phase | line rate | predicted_s | enforced_s | delta | absolute 2(N-1)/N*S/bw + 2*lat | implied traffic |
|---|---|---|---|---|---|---|
| before | 800 Gb/s | 0.001775335 | 0.004775064 | 168.97% | 0.001775335 (rel 1.69) | 3.87*S |
| before | 1600 Gb/s | 0.000892668 | 0.003892532 | 336.06% | 0.000887668 (rel 3.36) | 7.72*S |
| after | 800 Gb/s | 0.001775335 | 0.001775334 | 0.00006% | 0.001775335 (rel 6e-7) | 1.760*S |
| after | 1600 Gb/s | 0.000892668 | 0.000892666 | 0.00017% | 0.000892668 (rel 2e-6) | 1.770*S |

**Ratio doubled/base: before 0.815, after 0.5028.**  The remaining latency
floor is `2 * 5 us = 10 us`; the bandwidth term at 800 Gb/s is 1.765 ms, so the
ratio is 0.5 + 10us/1.77ms = 0.5028.

## Absolute reconciliation: the factor 2 is the /2 share, not a factor-2 error

The analytical price is `2*(n-1)*(alpha + (S/n)/bw)`.  The model's budget for
`bw` comes from the topology's `eff_bw_gbs`, and `scripts/cluster_step.py`'s
`build_topology` writes

    eff = bw if l.get("bw_is_bidirectional") else bw / 2.0

D1's NIC entries (`specs/b300_8x8.json`, `nodes[].nics[]`, `bw_gbs = 100.0`,
sourced "800 Gb/s per GPU, 1:1 GPU-to-NIC") carry **no** `bw_is_bidirectional`,
so `eff = 50 GB/s`.  At 50 GB/s the analytical 1.775 ms prices
`1.775e-3 * 50e9 = 88.8 MB = 1.76 * S` -- exactly the ring's 1.75*S traffic
(2(N-1)/N*S).  The "3.5*S at 100 GB/s" in the question is the same bytes priced
at the raw line rate; the factor 2 is the per-direction `/2` convention, and it
is recorded here rather than assumed away.  Whether the NIC should be marked
`bw_is_bidirectional: true` (ConnectX-8 is a full-duplex port) is a D1 decision
that would halve both models; it is not needed to make the enforcement agree
with its own topology.

## What this moves (acceptance 4)

| path | set by | moved | why |
|---|---|---|---|
| `tests/test_3v6d2_contention.py` | 5732291d | no | tests the fabric primitive, not the NCCL loop |
| `tests/test_3v6d3_nccl_enforce.py` | 28067ee2 | **yes** | the legacy delta rows move (0.006% -> 62-77% at the big end); the delta tests now use the analytical path, legacy stays the default for the collector |
| `experiments/gpu-sim-43hn/collect_table.py` | 28067ee2 | **yes** | splices `_run_once` with default `legacy=True`; its collected delta rows move |
| `experiments/gpu-sim-43hn/TRACE_4MIB.md` | 18d90fc6 | no | the 4 MiB rows are the net plugin's isend/EINVAL, not this loop |
| `scripts/cluster_step.py` | e87f1b9a | **yes** | the record engine sets `LEGACY=1` and reads `enforced_s`; its `comm_sim` rows move if regenerated |
| `experiments/gpu-sim-3v6d.4/summary.json` | 9288ecaa | historical | produced by cluster_step; not regenerated here; its absolute enforced-time rows are affected |
| `experiments/gpu-sim-7q3w.4/metrics.json` | a77968e9 | no | its training probe is gloo; no `enforced_s` |
| `gpu-sim-4tw`, `gpu-sim-64tp`, `gpu-sim-hc4w` | - | no | grep finds no reference to `enforced_s`/`delta_pct`/`LEGACY_TABLE` |
| `experiments/gpu-sim-pkb/phase_payload_table.md` | - | no | the P table was measured through real NCCL; the enforcement no longer uses P |

## Guard

`tests/test_gj6k_pipelined_enforcement.py` runs the real 8-rank allreduce on two
rings whose only variable is the line rate and asserts: ratio <= 0.55, monotone
in bw, |enforced - analytical| <= 5% at both rates, and
`enforced == 2*(n-1)/n*S/bw + 2*latency` within 1%.  The mutation
`gj6k_packet_latency` restores the per-packet loop and MUST fail that test
(measured: 1 failed under the mutation, 1 passed on this tree).

## Reproduce

    bash experiments/gpu-sim-gj6k/run.sh     # CPU only; writes metrics.json, job.json
