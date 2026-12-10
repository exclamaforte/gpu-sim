# gpu-sim-gj6k -- the fabric-calendar enforcement is pipelined: the ring can see a doubled line rate

## The bug (established by gpu-sim-ae2v)

The enforcement loop in `src/fakegpu_nccl.c` split a ring phase into
`_P = ceil(chunk(n)*S / 1 MiB)` fabric transfers and charged the hop latency
in **every** call:

    _nhops = 2(n-1) = 14, _P = 43 at 8 ranks x 50.4 MB
    14 * 43 = 602 fg_fab_transfer_ex(... lat ...) calls

Each packet's 14 hops were also completed before the next packet started (the
loop is sequential), so an 8-node ring paid **602 latency charges (14 hops x 43
packets)** where the ring owes two, and its latency floor alone was `602 *
5 us = 3.01 ms`, capping it at `50.44 MB / (602 * 5 us) = 16.8 GB/s`.  Doubling
D1's per-NIC line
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

The old branch paid 602 latency charges (14 hops x 43 packets); this one pays
**2** (one per phase: reduce-scatter, allgather), and the bandwidth term is the
whole phase traffic (1.75*S per rank), not one packet at a time.

## Measured, before and after (same 8-rank NIC ring, same payload)

`experiments/gpu-sim-gj6k/metrics.json` (produced by `measure.py`: before =
the tracked mutation restores the per-packet loop and rebuilds; after = this
tree):

| phase | line rate | predicted_s | enforced_s | delta | absolute 2(N-1)/N*S/bw + 2*lat | implied traffic |
|---|---|---|---|---|---|---|
| before | 800 Gb/s | 0.001775335 | 0.004775064 | 168.97% | 0.001775335 (rel 1.69) | 4.73*S |
| before | 1600 Gb/s | 0.000892668 | 0.003892532 | 336.06% | 0.000892668 (rel 3.36) | 7.72*S |
| after | 800 Gb/s | 0.001775335 | 0.001775334 | 0.00006% | 0.001775335 (rel 6e-7) | 1.760*S |
| after | 1600 Gb/s | 0.000892668 | 0.000892666 | 0.00017% | 0.000892668 (rel 2e-6) | 1.770*S |

**Ratio doubled/base: before 0.815, after 0.5028.**  The remaining latency
floor is `2 * 5 us = 10 us`, and it is paid at BOTH rates, so it does not halve:
with `T_bw = 1.765335 ms` at 800 Gb/s the ratio is
`(T_bw/2 + 10us) / (T_bw + 10us) = 0.0008926675 / 0.001775335 = 0.502816`.
(`0.5 + 10us/1.77ms = 0.5057` is what comes out if the latency term is halved
along with the bandwidth term; it is not.)

`tests/test_gj6k_finding_table.py` parses this table and recomputes every cell
from `metrics.json` with the rounding printed here, so a cell that disagrees
with the artifact fails the suite instead of surviving into a review
(gpu-sim-joi8).

## Absolute reconciliation: the factor 2 is the /2 share, not a factor-2 error

The pipelined price is stated once here, and every cell in the table above
follows from it:

    T_bw  = 2*(n-1)/n * S / bw_eff       (the ring's 1.75*S at rank 0's share)
    price = T_bw + 2*lat                 (one latency per phase, two phases)
    implied traffic = enforced_s * bw_eff / S
    rel   = |enforced_s - price| / price

Doubling the line rate halves `T_bw` and leaves `2*lat` unchanged, so the 1600
Gb/s rows are the 800 Gb/s rows with only the bandwidth term halved:
`price(1600) = (price(800) - 2*lat)/2 + 2*lat`, and for the after phase
`enforced(1600)/enforced(800)` is the 0.5028 above.  The branch this fix
replaced was the per-packet one, `2*(n-1)*lat*npackets + T_bw` (602*lat + T_bw),
which is what the before rows measure; no branch prices
`2*(n-1)*(alpha + (S/n)/bw)`.

The model's budget for `bw` comes from the topology's `eff_bw_gbs`, and
`scripts/cluster_step.py`'s `build_topology` writes

    eff = bw if l.get("bw_is_bidirectional") else bw / 2.0

D1's NIC entries (`specs/b300_8x8.json`, `nodes[].nics[]`, `bw_gbs = 100.0`,
sourced "800 Gb/s per GPU, 1:1 GPU-to-NIC") carry **no** `bw_is_bidirectional`,
so `eff = 50 GB/s`.  At 50 GB/s the analytical 1.775335 ms prices
`1.775335e-3 * 50e9 = 88.8 MB = 1.7599 * S`, which splits as the ring's 1.75*S
traffic (2(N-1)/N*S) plus the 2-latency term `10us * 50 GB/s = 500 kB = 0.01*S`
(1.75 + 0.01 = 1.76).  At the raw 100 GB/s the same time would price
`1.775335e-3 * 100e9 = 177.5 MB = 3.52*S`, which is the arithmetic the question
did.  The factor 2 is the per-direction `/2` convention, and it
is recorded here rather than assumed away.  Whether the NIC should be marked
`bw_is_bidirectional: true` (ConnectX-8 is a full-duplex port) is a D1 decision
that would halve both models; it is not needed to make the enforcement agree
with its own topology.

## The regime this table measures, and the branch it does not

Both models switch on the same ratio: `hop_s = (S/n)/bw` against the 5 us hop
latency.  The analytical path (`src/fakegpu_nccl.c:648-657`) takes two
branches:

    hop_s >  alpha_s :  phase = alpha_s + steps*hop_s     (hops overlap: ONE alpha)
    hop_s <= alpha_s :  phase = steps*(alpha_s + hop_s)   (hops serialise: steps alphas)

The measured table is entirely in the FIRST branch: at
`S = 50,438,144 B`, `hop_s = (S/8) / 50e9 = 126.1 us > 5 us`.  The
`5.86e-05%` figure (the after-800 row's `delta_pct`) is therefore an agreement
between the two models **as written in the bandwidth-dominated regime**; it is
not evidence that the enforced calendar is right for small messages, and no row
here licenses a small-message claim.

The enforced path (`src/fakegpu_nccl.c:939-947`) reserves one
`_phase_bytes = per_step * steps` window per phase and pays one `lat` per phase
(`:941`, `:945`), i.e. it implements the first branch unconditionally and has
no latency-dominated switch.  At `S = 1 MB` the two sides diverge:
`hop_s = 131,072 / 50e9 = 2.6 us < 5 us` gives the analytical
`7*(5 + 2.6) = 53.2 us` per phase against the enforced `5 + 17.5 = 22.5 us`, an
undercharge of `(steps-1)*alpha_s = 30 us` per phase (60 us per all-reduce at
`n = 8`).  The enforced calendar's missing regime switch is `gpu-sim-ugo9` (a
`src/` change with its own gate and verdict); this record does not claim it is
fixed.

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
