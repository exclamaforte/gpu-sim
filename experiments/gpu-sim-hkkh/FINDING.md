# gpu-sim-hkkh — A6 re-derived on the tree that carries gj6k + ugo9

**Verdict: A6's ratio claim is TRUE on the current tree — but the agreement it rests on is an
IMPLEMENTATION IDENTITY, not a validation of the latency term.** The enforced fabric
calendar and the analytical ring model (`fg_nccl_predict`) now call the *same* two-branch
formula: one alpha per phase (5 us), 10 us per all-reduce, at both line rates, so they agree
to 0.000% **by construction**. Two copies of one term cannot confirm that term. NVIDIA's ring
model charges `steps*alpha` = 35 us per phase, so the charge both sides make is 60 us short
per all-reduce at A6's regime (3.27%), and the ratio is unchanged either way (0.5028) — which
is why this record's ratio says nothing about latency, and why **gpu-sim-xyy1 (P0, blocking
gpu-sim-7q3w) is the bead that will decide the ring-phase convention and re-derive the
absolute times.**

The 0.815-vs-0.503 divergence ae2v recorded is
still reproducible — but only by the **legacy table model** (`GPUSIM_NCCL_LEGACY_TABLE=1`),
which still charges a packet latency per hop (602 charges, 3010 us). That is a model
choice, not the enforcement.

Everything below is measured on HEAD `2322cb6c` in this worktree by
`experiments/gpu-sim-hkkh/run.sh`; `metrics.json` is that script's output and `output.log`
is its verbatim log.

## STEP 0 — the discriminator: what each side charges for latency

Regime (ae2v's): 8 ranks, one ring all-reduce, bucket S = 50,438,144 B, 2 phases,
`FG_FAB_MAX_PAYLOAD` = 1 MiB, per-hop alpha = 5 us, D1 NIC line rate 800 -> 1600 Gb/s
(100 -> 200 GB/s of modelled link bandwidth).

| side | per phase | per all-reduce (2 phases) | where |
|---|---|---|---|
| **enforced fabric calendar** | 5.0 us | **10.0 us** | `src/fakegpu_nccl.c` ring branch: `hop_s = per_step/B` > `alpha_s`, so `phase_total = alpha + steps*hop_s`, `phase_lat = alpha` |
| **analytical ring model** (`fg_nccl_predict`, default) | 5.0 us | **10.0 us** | the SAME branch — since gj6k/ugo9 the default *is* the calendar, so this row is an identity, not an independent model |
| legacy table model (`GPUSIM_NCCL_LEGACY_TABLE=1`) | 43 x 5 us x 7 hop-charges | **3010.0 us (602 charges)** | `lat_term = lf*alpha*P`, `lf = 2*(n-1) = 14`, `P = ceil((n-1)/n*S/1MiB) = 43` |

`hop_s` at 100 GB/s per hop = 6,304,768 B / 100e9 = 63.05 us, well above alpha = 5 us, so the
pipelined branch is taken at **both** rates (31.52 us at the doubled rate). The gj6k-era
*difference* between the two sides (enforced 2*alpha per all-reduce vs analytical
(n-1)*alpha per phase) is gone — but only because both sides now call the same branch, which
is an identity. **The latency TERM is unchanged and still one hop**: NVIDIA's ring model
charges `steps*alpha` = 7 x 5 us = 35 us per phase (70 us per all-reduce), so both sides are
60 us short per all-reduce at this regime — see the correction below. At least the charge
arithmetic is asserted, not argued: `legacy_excess_matches_model: true` in `metrics.json`
checks (base_legacy - base_analytical) == (2*(n-1)*alpha*P - 2*alpha) = 3000.0 us exactly.

## STEP 1 — the measurement

```
base-analytical    pred=0.001775335 enf=0.001775334 delta=   0.000% regime=analytical_bandwidth
base-legacy        pred=0.004775335 enf=0.001775334 delta=  62.823% regime=latency
doubled-analytical pred=0.000892668 enf=0.000892666 delta=   0.000% regime=analytical_bandwidth
doubled-legacy     pred=0.003892668 enf=0.000892666 delta=  77.068% regime=latency
```

| quantity | value |
|---|---|
| t_base_enforced | 0.001775334 s |
| t_doubled_enforced | 0.000892666 s |
| **ratio_enforced** | **0.5028158081803199** |
| t_base_analytical | 0.00177533504 s |
| t_doubled_analytical | 0.00089266752 s |
| **ratio_analytical** | **0.5028163698047665** |
| ratio_legacy_model (the ae2v-era 0.815) | 0.8151611326521709 |
| **within_tolerance** | **true** (|0.50282-0.50282| <= 0.05, both inside 0.5 +/- 0.1) |

`enforced` is the runtime time of the collective through `libfakenccl.so`; `analytical` is
`fg_nccl_predict`; `legacy` is the same call with `GPUSIM_NCCL_LEGACY_TABLE=1`.

**Deviation from the bead's STEP 1 shape, stated because it changes what a reader may
infer:** the bead calls this "one GPU job (gpqueue, --max-runtime 15m)". The arm is
CPU-only by construction — ae2v's own `run.sh` header says no CUDA device is touched, and
7q3w.3's provenance records the GPU queue's guard killing an earlier arm for 0.2% GPU use.
Queueing it would violate the lab rule that CPU-only work never goes through the GPU
queue, so it was run directly (`job.json: gpu=false, cpu_only=true, why_no_gpu`). The wall
time is ~6 s, which is why the bead's note could say "a ~6 s control"; no timing in this
record comes from the host clock — the times are the fabric calendar's, as designed.

## STEP 2 — the rest of the epic surface, from existing records

**(a) NCCL_DEBUG names our plugin and the accepted ABI, for two NCCL versions: VERIFIED**
- `experiments/gpu-sim-7q3w.1/output.log:6` — `NCCL version 2.32.6+cuda13.5`, and
  `:9` — `NET/Plugin: Loaded net plugin u2o-minimal-net (v11)`.
- `experiments/gpu-sim-7q3w.1/output_cu12.log:5` — `NCCL version 2.32.6+cuda12.9`, and
  `:8` — `NET/Plugin: Loaded net plugin u2o-minimal-net (v11)`.
So both the cu13.5 and cu12.9 builds accept ABI **v11** and name the plugin.

**(b) A real all-reduce through torch.distributed with numerics bad=0: NOT VERIFIED — and
this is the gap that keeps the epic open.** There is no passing record anywhere in
`experiments/` that shows a numerically correct collective with a job id. What exists is
`experiments/gpu-sim-7q3w.3/provenance.md:209` — "The collective is carried out by device
kernels; the simulator does not execute NCCL's kernels, so `d_out` never becomes the sum.
The arm reports `bad=1048576` instead of pretending" — i.e. the numerics arm is blocked by
the same root cause as the data path (no kernel execution), measured rather than assumed.
The only `bad=0` strings in the tree are 7q3w.3's *negative-control* assertion lines, where
the value is reported while the run fails on other assertions; they are not a pass, and I
do not count them as one.

**(c) The error budget, including smhb's driver-substitution line: VERIFIED as a record**
`experiments/gpu-sim-smhb/NOTES.md:127` — "NCCL v2.32.6-1's embedded cudart 13.0 returns
`cudaErrorSoftwareValidityNotEstablished` (103, "integrity checks failed") ... A fake
driver cannot sign itself, so acceptance 1-3 cannot be met on the pinned wheel -- this is a
measured vendor property, not a defect in the harness", with the retest routed to
gpu-sim-xm7v. The numeric error budget for the aliased-GPU increment is
`experiments/gpu-sim-7q3w.4/findings.md` section 12.4 (preflight floor 10576 MiB, 57 MiB
margin, refusal at 10496 MiB).

## Consequence for the epic (gpu-sim-7q3w)

- Condition (a) from the PI's 2026-12-10 02:29 ruling — "the enforced fabric calendar
  reproduces the analytical ring ratio ~0.503 under a doubled line rate AND the two sides
  agree on what they charge for latency" — is **satisfied as an ENFORCED==ANALYTICAL
  identity, not as validation of the latency term**: 0.50282 vs 0.50282 and 10 us vs 10 us
  per all-reduce, where both sides are the same code path. The shared charge is one hop,
  where NVIDIA's ring model charges 70 us per all-reduce, so the identity bounds the
  arithmetic and says nothing about which term is right. The latency question is OPEN and
  belongs to gpu-sim-xyy1 (P0, blocking 7q3w).
- The **acceptance surface is not**: item (b) has no record. The epic therefore stays OPEN
  and this bead files the successor rather than closing it on the strength of (a) alone.

## Absolute times, and what they do NOT show (PI 22:49Z and 23:11Z corrections)

A ratio can hide a shared error, so here are the absolute numbers at both rates:

| arm | base | doubled | absolute move | ratio |
|---|---|---|---|---|
| enforced runtime | 1.775334 ms | 0.892666 ms | -0.882668 ms | 0.5028158 |
| analytical (`fg_nccl_predict`) | 1.77533504 ms | 0.89266752 ms | -0.88266752 ms | 0.5028164 |
| legacy table model | 4.77533504 ms | 3.89266752 ms | -0.88266752 ms | 0.8151611 |

The enforced and analytical times agree to 1.04 ns at the base rate and 0.52 ns at the
doubled rate (5.9e-7 relative). That is what an IDENTITY looks like: both sides execute the
same branch, so the agreement bounds the arithmetic, not the model. **It is not evidence that
10 us per all-reduce is the correct latency**, and this section exists to say so in absolute
terms rather than in ratios:

- the calendar charges **10.0 us per all-reduce**, 0.56% of the 1775.3 us base time;
- NVIDIA's ring model charges `2*steps*alpha` = 2 x 7 x 5 us = **70.0 us per all-reduce**;
  pipelining overlaps the TRANSFER, never the pipeline fill, so the last chunk still crosses
  7 hops and each link still carries 7 chunks in the phase;
- so the coded time is **60.0 us short**: 1774.0 us coded vs 1834.0 us corrected at A6's
  regime (50.4 MB, 50 GB/s), **3.27%**. The PI verified this numerically and recorded it in
  gpu-sim-xyy1; at THIS record's regime (100 GB/s) the same 60.0 us is 3.27% of the corrected
  1835.3 us;
- the shortfall grows to **~42% near the crossover** (81.4 vs 141.4 us per all-reduce, hop_s
  just above alpha) and the branch is **non-monotone**: hop_s 4.999 us gives a 69.993 us
  phase, hop_s 5.001 us gives 40.007 us — a FASTER link predicting a phase **75% slower**;
- the RATIO does not move under any of this (0.5028 either way), which is exactly why
  neither ae2v nor this bead could see it.

Those figures are the PI's, verified numerically and recorded in gpu-sim-xyy1 (bd comment
2026-12-10 23:11); this bead did not re-measure them and does not settle them. **gpu-sim-xyy1
(P0, blocking gpu-sim-7q3w) is the bead that will decide the ring-phase convention and
re-derive every absolute time here.** Until it lands, what this record states is a
measurement of the code that exists, not a validation of its latency term.

For contrast — this is the whole of ae2v's 0.815 — the legacy table model pays 3010.0 us per
all-reduce (602 charges, 169% of 1775 us), so the two models differ in absolute terms by
3.0 ms: the size of the whole divide, not a rounding matter. That divergence says the
ENFORCEMENT changed; it says nothing about which latency term is right.
