# xyy1 — the ring phase charges ONE hop of latency where NCCL charges `steps`

**Status:** STEP 0, STEP 1 and STEP 2 complete; STEP 3 audit open (rows verified so
far are listed below, the rest are named). Landed records are NOT rewritten: ae2v's
and hkkh's `metrics.json` are byte-identical to their landed versions (verified by
sha256 before and after the re-derivation, 562b449e… and 48e2b2ee…).

**Worktree:** `.lab/wt/gpu-sim-xyy1`, branch `lab/gpu-sim-xyy1`, base `a254c534`.

## The defect

`fg_nccl_predict` priced a ring phase with two branches:

    if (hop_s > alpha_s)  T = alpha_s + steps*hop_s   (one hop's latency)
    else                  T = steps*(alpha_s + hop_s)

NCCL's ring model is `T = 2(n-1)*alpha + 2(n-1)/n*S/B` per allreduce — i.e.
`steps*(alpha+hop_s)` per phase, in **both** regimes. Pipelining overlaps the
transfer, never the pipeline fill: the last chunk still crosses `steps` hops and each
link still carries `steps` chunks per phase, so a phase pays `steps*alpha` of latency
whether or not a hop's transfer outlasts a hop latency.

Consequences at n=8 (steps=7), alpha=5 us:

| regime | old price/phase | NCCL | shortfall |
|---|---|---|---|
| A6 (50.4 MB, 50 GB/s, hop 126.1 us) | 5 + 882 = 887.0 us | 7*(5+126.1) = 917.7 us | 30 us/phase, 60 us/allreduce = **3.27%** |
| hop_s just above alpha (≈5.001 us) | 5 + 35.0 = 40.0 us | 7*(5+5.001) = 70.0 us | 30 us/phase = **42.9%** |

And the switch was non-monotone: hop_s 4.999 us → 69.993 us, hop_s 5.001 us →
40.007 us. **A faster link predicted a SLOWER phase**, by 74.95%.

## STEP 0 — the code's own numbers, pre-fix (commit c9e4d434)

One real allreduce per row through `libfakenccl.so` (`experiments/gpu-sim-xyy1/run.sh`,
`--mode analytical`), n=8, alpha=5 us, effective 25 GB/s per direction. Preserved as
`metrics_pre_fix.json` / `output_pre_fix.log`.

| hop_s (us) | 0.01 | 1 | 4.9 | 5.0 | 5.1 | 10 | 63.05 | 126 |
|---|---|---|---|---|---|---|---|---|
| phase (us) | 35.07 | 42.0 | 69.3 | **40.0** | 40.7 | 75.0 | 446.35 | 887.0 |
| allreduce (us) | 70.14 | 84.0 | 138.6 | **80.0** | 81.4 | 150.0 | 892.7 | 1774.0 |

- (a) monotone non-decreasing in hop_s: **FAIL** at 4.9 → 5.0 (allreduce 138.6 →
  80.0 us, −42.28%).
- (b) phase ≥ steps*alpha = 35 us: **PASS** (the fill was already paid in the
  latency branch; the defect was the bandwidth branch charging one hop).
- boundary pair 4.999 → 5.001 us: 139.986 → 80.014 us. The faster link is **74.95%
  slower**; tolerance is 1%.

**A second defect the switch exposed, and the cleanest argument against it:** at
`hop_s == alpha` *exactly* the code took the PIPELINED branch (40.000 us, not 70.000).
`hop_s > alpha_s` on doubles: `(50.4e6/8)/(25e9)` and `5e-6` differ by one ulp, so the
branch was not a function of the physical quantity — two links that are physically
identical were priced 75% apart. A branch on a floating-point equality has no correct
answer; the collapse removes the question.

## STEP 1 — the ruling, and what moved

**Ruling (PI, 02:19Z, and independently the reading of NCCL's ring model):**
`T_phase = steps*(alpha + hop_s)` in both regimes; `regime` survives as a display
label, never a price.

Three sites, one formula (commit ff3a3cd7):

| site | before | after |
|---|---|---|
| `fg_nccl_predict` (analytical) | two branches | `steps*(alpha+hop_s)`, `steps*alpha` |
| enforced calendar window | 1 window/phase above the switch, `steps` below | **one window per ring step, always** |
| `epic_cluster/nccl_cost.py::_ring_phase` | two branches | same collapse; `regime` is a label |

The Python mirror had to move with the C: the agreement tests compare the two, and a
3.38% C/Python disagreement would have made those tests measure the mirror, not the
physics. `GPUSIM_NCCL_LEGACY_TABLE` is untouched — landed records cite its 602 charges.

**Replaced pins — what each protected, and whether the claim MOVES** (commit 628ee696):

| pin | claim it protected | does the claim move? | corrected number lives |
|---|---|---|---|
| `ugo9::test_bandwidth_dominated_rows_stay_pipelined` | above hop_s==alpha the calendar reserves ONE window and the phase costs one alpha (gj6k's pipelined form) | **YES**: 50.4 MB enforced/predicted 1775.3 → 1835.3 us, **+3.38%** | `test_bandwidth_dominated_rows_charge_every_hop`, and the record's table in `experiments/gpu-sim-xyy1/metrics.json` |
| `gj6k::test_enforced_matches_the_pipelined_ring` | the self-consistency claim itself: enforced == analytical == `2(n-1)/n*S/bw + 2*alpha` | **YES**: same row, **+3.38%**; the *claim* (enforced matches the analytical ring) SURVIVES, the *number* moves | same test, now asserting `2(n-1)/n*S/bw + 2*(n-1)*alpha` |

`ugo9_missing_switch` was **repointed, not retired**: it now restores the retired
branch in `fg_nccl_predict`, so it tests "the switch must stay missing". Planted, the
bound arm alone goes red; restored, 36/36 across the seven affected files pass.

**Boundary after the fix** (fixed tree, two runs byte-identical):

| hop_s (us) | 0.01 | 1 | 4.9 | 5.0 | 5.1 | 10 | 63.05 | 126 |
|---|---|---|---|---|---|---|---|---|
| phase (us) | 35.07 | 42.0 | 69.3 | **70.0** | 70.7 | 105.0 | 476.35 | 917.0 |
| allreduce (us) | 70.14 | 84.0 | 138.6 | **140.0** | 141.4 | 210.0 | 952.7 | 1834.0 |

monotone **PASS**; phase ≥ 35 us **PASS**; boundary 4.999 → 5.001 us moves **−0.02%**
(was +74.95%), tolerance 1%.

## STEP 2 — re-derivation on the fixed tree

Both `run.sh` scripts write `experiments/<id>/metrics.json` **in place**. They were run
with the landed file backed up and restored under a `trap`, and the restoration was
verified byte-identical by sha256 afterwards. The new outputs are committed under
`experiments/gpu-sim-xyy1/step2/`. **No landed record was rewritten.**

### hkkh — the clean xyy1-only before/after (its record is post-ugo9/gj6k)

| field | landed (a254c534) | fixed tree | delta |
|---|---|---|---|
| `t_base_analytical_s` | 0.00177533504 | 0.00183533504 | +60.0 us, **+3.38%** |
| `t_base_enforced_s` | 0.001775334 | 0.001835330 | +60.0 us, **+3.38%** |
| `t_doubled_analytical_s` | 0.00089266752 | 0.00095266752 | +60.0 us, **+6.72%** |
| `t_doubled_enforced_s` | 0.000892666 | 0.000952658 | +60.0 us, **+6.72%** |
| `ratio_analytical` | 0.5028 | 0.5191 | the halving claim still holds (band 0.4–0.6) |
| `ratio_enforced` | 0.5028 | 0.5191 | same |
| `legacy_excess_over_calendar_us` | 3000.0 | 2940.0 | the legacy gap shrinks by the 60 us the calendar now charges |
| `legacy_excess_matches_model` | true | **false** | the model row expected the retired 1775.3 us calendar |
| `latency_us_per_phase_*` | 5.0 | 5.0 | **script-derived, not code-derived** — see the pin note |

The absolute shortfall is the same 60.0 us at both rates; it is a larger *fraction* at
the doubled rate because the bandwidth term halved. **The ratio verdict is unaffected**
(one code path on both sides), which is why hkkh's land decision stands.

**hkkh's pin survives the collapse because it asserts the LANDED record's relational
invariants** — both sides charge the same latency, the ratios are in the A6 band
0.4–0.6, the legacy charge count is 602, and each ratio is derived from the two times
it sits between. It reads `experiments/gpu-sim-hkkh/metrics.json`, which xyy1 does not
rewrite; pointed at a *fresh* derivation it would (correctly) go red on the 5.0 us
per-phase field, which is precisely the superseded claim listed above.

### ae2v — historical negative, and the diff is NOT xyy1-only

`experiments/gpu-sim-ae2v/metrics.json` was written **2026-12-09**, before gj6k (pipelined
enforcement) and ugo9 landed. Its stored enforced column is the **602-charge** price
(4.775 ms), so re-running it today conflates xyy1 with two already-landed fixes:

| run | predicted (stored → fixed) | enforced (stored → fixed) |
|---|---|---|
| base-analytical | 1.775335 → 1.835335 ms (**+3.38%**, xyy1) | 4.775064 → 1.835330 ms (−61.6%: gj6k/ugo9 removed 588 of the 602 charges, then +3.38% xyy1) |
| base-legacy | 4.775335 → 4.775335 ms (legacy table, unchanged) | same 4.775064 → 1.835330 |
| doubled-analytical | 0.892668 → 0.952668 ms (**+6.72%**, xyy1) | 3.892532 → 0.952658 |
| doubled-legacy | 3.892668 → 3.892668 ms | same |

**The a6 verdict inverts, and this is the STEP 2 finding with the widest reach:**
the stored record says the enforced calendar agrees with the *legacy* table (0.0057%)
and disagrees with analytical (168.97%) — "A6 NOT MEASURABLE". On the fixed tree the
enforced calendar agrees with **analytical** (0.0003%) and disagrees with legacy
(160.2%), and the enforced ratio to a doubled line rate is **0.519**, inside A6's
halving band. **A6's suspension was a consequence of the pre-gj6k enforcement, not of
this code's ring model.** ae2v's `check.py` still asserts the retired formula (its
`problems` list now fails with "formula 0.001775335 vs predicted 0.001835335 (3.27%)"),
which is the separate reshape filed as `gpu-sim-yc8k`; per the PI's ruling the
historical record is not regenerated. A NEW bead should re-derive A6 on the fixed tree
— that is a 7q3w numerics question, not a record edit.

## STEP 3 — audit of landed absolute-time claims (in progress)

Two doors into the same defect: the C path (`fg_nccl_predict` / `libfakenccl.so` via
`probe.py`) and the **Python mirror** (`epic_cluster/nccl_cost.py`), which now moves by
the same 3.38% even when no C is involved.

Landed records carrying absolute time on this path (`grep '"t_\|enforced_s\|predicted_s\|phase_total\|allreduce_us\|latency_us_per' experiments/*/metrics.json`):
`ae2v`, `gj6k`, `hkkh`, `m3d.10`, `u2o.6.6.4`, `ugo9`, `xyy1`.

| record | reads absolute time off | moves? | status |
|---|---|---|---|
| `hkkh` | C path, A6 regime, ratio-only verdict | absolute +3.38%/+6.72%; ratio unaffected | **verified** (table above); record untouched |
| `ae2v` | C path + legacy table | conflicted with 2 landed fixes; a6 inverts | **verified** (table above); record untouched |
| `gj6k` | C path, enforced vs ring | +3.38% on the same row; test repointed | **verified** (commit 628ee696) |
| `ugo9` | C path, latency-dominated rows | **no move** — below the switch both forms agree; its own numbers (46.7 vs 106.7 us) stand | **verified** by construction + the passing arm |
| `m3d.10` | `epic_cluster.link_model.predict(..., "ring_allreduce")` | **NO MOVE**: link_model's ring latency term is `hops_per_phase * alpha` per phase (link_model.py:207-208), not the one-hop branch; it never read xyy1's defect. Its `pieces_per_phase` fidelity question is separate (`gpu-sim-8nt`) | **verified** (no edit) |
| `u2o.6.6.4` | nothing on either door (no `fg_nccl_predict`, `libfakenccl`, `probe.py`, `nccl_cost` or `epic_cluster` reference in the artifact) | **NO MOVE**: the record carries `inputs_used`/`verdict_summary`, no absolute time on this path | **verified** (no edit) |
| `u5r4` sweeps (u2o family) | C path if they re-measure across the crossover | **OPEN**: classify each sweep row that sits inside 4.9–5.1 us (where the old price was 42% short) before citing it | **OPEN** |
| `7q3w.4`, `3v6d.4/.5`, `5o4.4/.5/.6`, `43hn`, `4yw`, `54m`, `6bi`, `8nt`, `8sy` | Python mirror (`nccl_cost` / `epic_cluster`) | any record whose stated number came from `nccl_cost.predict` moves by the same 3.38% at A6's regime | **OPEN** |

The open rows are the remaining STEP 3 work: for each, either its claim is a ratio
(invariant) or it is an absolute time that moves, in which case the audit table names
the direction (+3.38% at A6's regime, +6.72% at the doubled rate) and where the
corrected number lives. No landed record is edited by this bead.

**A third copy of the retired branch, named and deliberately not edited:**
`experiments/gpu-sim-ae2v/check.py:36-41` encodes the one-hop formula as the record's
own assertion. It stays (it is the historical record's checker, and `gpu-sim-yc8k` is
the reshape) and it is why a re-run of ae2v's `run.sh` today reports "formula
0.001775335 vs predicted 0.001835335 (3.27%)" instead of passing.

### bch9 / elq2 — the Python door changed a CHOSEN PARALLEL CONFIG

This is the audit's sharpest case, and it never touches C. `experiments/gpu-sim-bch9/
gen_metrics.py` prices through `epic_cluster/parallelism_search` -> `nccl_cost.py`,
the mirror xyy1 collapsed, and `experiments/gpu-sim-elq2/metrics.json` was priced on
the OLD mirror.

**DECISION-LEVEL RESULT:** a **3.38%** ring-phase error in the Python mirror changed
the **chosen parallel configuration** for `('llama3-8b', 'ring all_to_all', 1)` from
`tp=5 pp=10 cp=16` to `tp=2 pp=20 cp=20` — with no C involved. The row's margin
between those two candidates is 2.30%, i.e. *smaller than the price error*, so the
old ordering could not survive the correction; the test asserts that relation, so a
flip from any other cause fails.

**bch9/elq2 reproducibility is UNPINNED until `gpu-sim-bbx5` lands** a new record on
the collapsed mirror (field-by-field delta vs both landed records, drift pin on the
new record, hash assertion that neither landed record changed). `tests/test_bch9.py`
now pins the SUPERSESSION rather than a reproduction: the landed bytes are unchanged
(sha256 `199f0514...` for bch9, `d83880cb...` for elq2, recorded in
`step2/bch9-superseded.json`), gen_metrics exits 1 with the known reason, the flipped
row is asserted by name and direction, and the moved-field set must equal the
enumerated table below EXACTLY — any drift outside it, in either direction, fails.
Neither landed record is rewritten.

**The delta table accounts for ALL 31 moved fields** (`step2/bch9-superseded.json`
carries the same list, machine-readable):

| path | landed | fixed tree |
|---|---|---|
| `/aggregates/worst_regret_pct_max` | 3.3173 | 3.3176 |
| `/elq2_cross_check/mismatches` | [] | ["base_winner mismatch ('llama3-8b', 'ring all_to_all',... |
| `/rows[0]/base_margin_pct` | 1.57 | 2.3 |
| `/rows[0]/base_winner` | tp=5 pp=10 cp=16 dp=1 zero=0 | tp=2 pp=20 cp=20 dp=1 zero=0 |
| `/rows[0]/distinct_winners[0]/config` | tp=5 pp=10 cp=16 dp=1 zero=0 | tp=2 pp=20 cp=20 dp=1 zero=0 |
| `/rows[0]/minimax_config` | tp=5 pp=10 cp=16 dp=1 zero=0 | tp=2 pp=20 cp=20 dp=1 zero=0 |
| `/rows[2]/base_margin_pct` | 0.75 | 0.83 |
| `/rows[2]/base_worst_case_regret_pct` | 0.6388 | 0.5563 |
| `/rows[2]/distinct_winners[0]/factor_hi` | 0.89119 | 0.881906 |
| `/rows[2]/distinct_winners[1]/factor_lo` | 0.900572 | 0.89119 |
| `/rows[2]/minimax_worst_case_regret_pct` | 0.6388 | 0.5563 |
| `/rows[3]/base_margin_pct` | 0.88 | 0.99 |
| `/rows[3]/base_worst_case_regret_pct` | 0.9024 | 0.7957 |
| `/rows[3]/distinct_winners[0]/factor_hi` | 0.900572 | 0.881906 |
| `/rows[3]/distinct_winners[1]/factor_lo` | 0.909091 | 0.89119 |
| `/rows[3]/minimax_worst_case_regret_pct` | 0.9024 | 0.7957 |
| `/rows[4]/base_margin_pct` | 4.11 | 4.13 |
| `/rows[5]/base_worst_case_regret_pct` | 2.7417 | 2.7843 |
| `/rows[5]/minimax_worst_case_regret_pct` | 2.7417 | 2.7843 |
| `/rows[6]/base_margin_pct` | 0.2 | 0.21 |
| `/rows[6]/base_worst_case_regret_pct` | 0.7819 | 0.7727 |
| `/rows[6]/distinct_winners[0]/factor_hi` | 0.958975 | 0.948985 |
| `/rows[6]/distinct_winners[1]/factor_lo` | 0.969071 | 0.958975 |
| `/rows[6]/minimax_worst_case_regret_pct` | 0.7819 | 0.7727 |
| `/rows[7]/base_margin_pct` | 0.44 | 0.46 |
| `/rows[7]/base_worst_case_regret_pct` | 0.8293 | 0.8172 |
| `/rows[7]/distinct_winners[0]/factor_hi` | 0.929315 | 0.919633 |
| `/rows[7]/distinct_winners[1]/factor_lo` | 0.939098 | 0.929315 |
| `/rows[7]/minimax_worst_case_regret_pct` | 0.8293 | 0.8172 |
| `/rows[9]/base_worst_case_regret_pct` | 3.3173 | 3.3176 |
| `/rows[9]/minimax_worst_case_regret_pct` | 3.3173 | 3.3176 |

### The hkkh printed-vs-priced hop (PI-required note)

hkkh's FINDING derives `hop_s` from the **raw spec** 100 GB/s (63.05 us) while the code
priced the **effective** 50 GB/s (126.1 us). The ratio verdict is unaffected (one code
path both sides), the landed record is not edited, and **the FINDING must not be
quoted as if 63.05 us were the priced hop**. This note is the audit's entry for it.
