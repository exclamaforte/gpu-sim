# gpu-sim-hkkh — A6 re-derived: the ring phase charges steps alphas (gpu-sim-xyy1)

**Verdict: A6's halving claim survives the collapse, and the latency term the landed record was
blind to is now charged.** The enforced fabric calendar and the analytical ring model
(`fg_nccl_predict`) call the *same* branch, so their agreement is an IMPLEMENTATION IDENTITY and
not a validation of the latency term. What changed is what that branch charges: NCCL's ring price,
`steps*(alpha + hop_s)` per phase = 35 us/phase and **70 us per all-reduce** (gpu-sim-xyy1, landed
at `322a25cb`), instead of the one-alpha fill the landed record priced at 5 us/phase.

That correction adds 60.0 us to every absolute time here — `(steps-1)*alpha` per phase, twice —
and moves the ratio **0.5028 -> 0.5191 (+3.2%)**. The landed record also said the ratio would not
move "either way"; that was wrong arithmetically, and it is corrected below. What IS true is that
the ratio cannot tell the two conventions apart: 0.5028 and 0.5191 are both "about 0.5" in a
0.4-0.6 band, which is why neither ae2v nor the first version of this arm could see a 60 us
shortfall in a 1775 us collective.

The 0.815-vs-0.519 divergence ae2v recorded is still reproducible — but only by the **legacy table
model** (`GPUSIM_NCCL_LEGACY_TABLE=1`), which still charges a packet latency per hop (602 charges,
3010 us). xyy1 does not touch it, so its ratio is bit-identical to ae2v's 0.8151611326521709. That
is a model choice, not the enforcement.

`metrics.json` is `run.sh`'s output and `output.log` is its verbatim log. The latency/bandwidth
split is DERIVED from the model's own predictions at two bucket sizes (gpu-sim-uei5), so no number
here is a second hand-copy of the pricing rule; the rule's *shape* is asserted instead
(`ring_charges_steps_alphas_per_phase`), and the arm REFUSES to write a record if it does not
hold. The tip is not restated in this prose: `output.log` is the run's own transcript and the
`bd comment` on the bead names the branch and commit that carry this file.

## STEP 0 — the discriminator: what each side charges for latency

Regime (ae2v's): 8 ranks, one ring all-reduce, bucket S = 50,438,144 B, 2 phases,
`FG_FAB_MAX_PAYLOAD` = 1 MiB, per-hop alpha = 5 us, D1 NIC line rate 800 -> 1600 Gb/s
(100 -> 200 GB/s of modelled link bandwidth).

| side | per phase | per all-reduce (2 phases) | where |
|---|---|---|---|
| **enforced fabric calendar** | **35.0 us** | **70.0 us** | `src/fakegpu_nccl.c` ring branch: `phase_total = steps*(alpha_s + hop_s)`, `dur = 2 * phase_total` (gpu-sim-xyy1) |
| **analytical ring model** (`fg_nccl_predict`, default) | 35.0 us | 70.0 us | the SAME branch — since gj6k/ugo9 the default *is* the calendar, so this row is an identity, not an independent model |
| legacy table model (`GPUSIM_NCCL_LEGACY_TABLE=1`) | 43 x 5 us x 7 hop-charges | **3010.0 us (602 charges)** | `lat_term = lf*alpha*P`, `lf = 2*(n-1) = 14`, `P = ceil((n-1)/n*S/1MiB) = 43` |

`hop_s` at the base rate is 6,304,768 B / 50e9 = **126.10 us**, well above alpha = 5 us, and 63.05 us
at the doubled rate. Note the divisor: the model prices the per-DIRECTION bandwidth, half the D1
line rate (ae2v's `topology.py:59`), so 100 GB/s of line rate buys a 50 GB/s hop. Both rates sit on
the same side of `hop_s == alpha`, and since the collapse the label no longer changes the price at
all — `per_rate.*.regime` is a display label.

**The fix is in the charge, not in the agreement.** The former two-branch price charged ONE alpha
per phase in the bandwidth-dominated branch (`alpha + steps*hop_s`), short by `(steps-1)*alpha` per
phase — 60.0 us per all-reduce here. xyy1 charges `steps*alpha` = 7 x 5 us = 35 us per phase on
both sides of the switch, because pipelining overlaps the TRANSFER, never the pipeline fill. The
arithmetic is asserted, not argued: `legacy_excess_matches_model: true` in `metrics.json` checks
(base_legacy - base_analytical) == 2*(n-1)*alpha*P - 2*steps*alpha = 3010.0 - 70.0 = 2940.0 us
exactly, and `ring_charges_steps_alphas_per_phase: true` checks the latency/bandwidth split that
was DERIVED from the model's own predictions at two bucket sizes.

## STEP 1 — the measurement

```
base-analytical        bytes= 50438144 pred=0.001835335 enf=0.001835330 delta=   0.000% regime=analytical_bandwidth
base-legacy            bytes= 50438144 pred=0.004775335 enf=0.001835330 delta=  61.566% regime=latency
doubled-analytical     bytes= 50438144 pred=0.000952668 enf=0.000952658 delta=   0.001% regime=analytical_bandwidth
doubled-legacy         bytes= 50438144 pred=0.003892668 enf=0.000952658 delta=  75.527% regime=latency
base-analytical-half   bytes= 25219072 pred=0.000952668 enf=0.000952658 delta=   0.001% regime=analytical_bandwidth
doubled-analytical-half bytes= 25219072 pred=0.000511334 enf=0.000511322 delta=   0.002% regime=analytical_bandwidth
```

The last two rows are the derivation, not a second experiment: the ring price is linear in the
bucket size, so `t(S)` and `t(S/2)` at one line rate give the latency (intercept) and the
bandwidth term (slope). Doing it at BOTH line rates makes the split checkable, and both checks hold:
the latency is 70.0 us at 100 GB/s and at 200 GB/s (bandwidth-independent) and the slope halves.

| quantity | value |
|---|---|
| t_base_enforced | 0.001835330 s |
| t_doubled_enforced | 0.000952658 s |
| **ratio_enforced** | **0.5190663259468324** |
| t_base_analytical | 0.00183533504 s |
| t_doubled_analytical | 0.00095266752 s |
| **ratio_analytical** | **0.5190700876064569** |
| ratio_legacy_model (ae2v's 0.815, untouched by xyy1) | 0.8151611326521709 |
| latency per all-reduce, derived (both rates) | 70.0 us = 2 x 35.0 us |
| effective bandwidth per direction, derived | 50.0 -> 100.0 GB/s |
| **within_tolerance** | **true** (|0.51907-0.51907| <= 0.05, both inside 0.5 +/- 0.1) |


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
- Condition (a) from the PI's 2026-12-10 02:29 ruling — "the enforced fabric calendar
  reproduces the analytical ring ratio ~0.503 under a doubled line rate AND the two sides
  agree on what they charge for latency" — is **satisfied as an ENFORCED==ANALYTICAL
  identity, not as validation of the latency term**: 0.51907 vs 0.51907 and 70 us vs 70 us
  per all-reduce, where both sides are the same code path. The shared charge is now NCCL's
  ring price (`steps*alpha` per phase; gpu-sim-xyy1 landed at `322a25cb`), so the identity
  bounds the arithmetic and still says nothing about whether that price is right. The
  CONVENTION question is closed; the validation question is not. The ratio moved
  0.5028 -> 0.5191 when the collapse landed and both values are inside the 0.4-0.6 band.
- The **acceptance surface is not**: item (b) has no record. The epic therefore stays OPEN
  and this bead files the successor rather than closing it on the strength of (a) alone.

## Absolute times, and why the ratio cannot police them (PI 22:49Z/23:11Z, xyy1, uei5)

A ratio can hide a shared error, so here are the absolute numbers at both rates, with the charge
xyy1 landed:

| arm | base | doubled | absolute move | ratio |
|---|---|---|---|---|
| enforced runtime | 1.835330 ms | 0.952658 ms | -0.882672 ms | 0.5190663 |
| analytical (`fg_nccl_predict`) | 1.83533504 ms | 0.95266752 ms | -0.88266752 ms | 0.5190701 |
| legacy table model | 4.77533504 ms | 3.89266752 ms | -0.88266752 ms | 0.8151611 |

The enforced and analytical times agree to 5.04 ns at the base rate and 9.52 ns at the doubled
rate (~5e-6 relative). That is what an IDENTITY looks like: both sides execute the same branch, so
the agreement bounds the arithmetic, not the model. **It is not evidence that 35 us per phase is
the correct latency**, and this section exists to say so in absolute terms:

- the calendar now charges **70.0 us per all-reduce** (2 x 35.0), 3.81% of the 1835.3 us base
  time; the derived split states it from the model's own outputs, at both line rates;
- it charged **10.0 us** when this record first landed: the two-branch price took ONE alpha in the
  bandwidth-dominated branch, short by `(steps-1)*alpha` = 30 us per phase. That is the defect
  gpu-sim-xyy1 was filed for, and `322a25cb` is its land;
- the shortfall was ~42% near the crossover and the branch was NON-MONOTONE there (hop_s 4.999 us
  -> 69.993 us phase, 5.001 us -> 40.007 us): a FASTER link predicting a 75% SLOWER phase. Those
  are xyy1's figures, verified numerically there; this bead does not re-measure them;
- **the ratio moved 0.5028 -> 0.5191 (+0.0163, +3.2%)** — see below.

### What the landed version of this record got wrong

The landed record asserted, and this file repeated, that "the RATIO does not move under any of
this (0.5028 either way)". That is false arithmetic: the extra charge is a constant added to both
times, and `(A/2 + L)/(A + L)` is not independent of `L` — with L = 10 us the ratio is 0.5028, with
L = 70 us it is 0.5191. The claim that IS true, and that a reader should keep, is weaker and more
useful: the ratio cannot DISCRIMINATE, because 0.4-0.6 contains both conventions. Insensitivity is
why ae2v and the first hkkh arm both missed a 3.3% absolute error, and it is why the epic's
condition (a) has to be read on the absolute times, not on the ratio.

The other defect was mechanical, and gpu-sim-uei5 is the fix: `run.sh` carried its OWN copy of the
pricing rule (`phase_total = alpha + steps*hop_s`) in Python and wrote `latency_us_per_phase` from
that copy, so when the C code changed the record kept reporting 10 us/phase from arithmetic nobody
re-derived. The latency is now the intercept of `t(S)` and `t(S/2)` — the model's own outputs —
and the arm REFUSES to write a record if the derived split is not `steps*alpha` per phase, if the
latency moves with the line rate, or if the bandwidth slope does not halve.

For contrast — this is the whole of ae2v's 0.815 — the legacy table model pays 3010.0 us per
all-reduce (602 charges, 164% of the 1835.3 us calendar), so the two models differ in absolute
terms by 2.94 ms: the size of the whole divide, not a rounding matter. xyy1 does not touch that
arm, so its ratio is bit-identical to ae2v's; the divergence says the ENFORCEMENT changed, and
nothing about which latency term is right.
