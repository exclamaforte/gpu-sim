# gpu-sim-3v6d.4: what (a) actually shows, with the derivation in the record

The reviewer's blocker was that the (a) explanation cited numbers that were not in the
record and one premise that is wrong. Both are fixed here: the numbers below are rows of
`model_history.json`, produced by `derive_model_history.py`, which prices the bead's target
config (`tp1-pp1-cp1-dp8-z3`) with the `parallelism_search` of each commit in a disposable
worktree -- nothing is checked out -- at the record's `f = 0.25`.

| label | commit | price path | target comm | target compute | target rank at f | exact ties at the minimum | min step at f |
|---|---|---|---|---|---|---|---|
| 5o4.5 tip, sensitivity engine | fa2d4113 | legacy single-fabric, 900 GB/s (the tree predates the spec file) | **8.0824 ms** | 51.6259 ms | 1 of 46 | **2** | 51.6259 ms |
| 5o4.5 tip, record engine | fa2d4113 | legacy single-fabric, 900 GB/s | 4.0417 ms | 51.6259 ms | 1 of 46 | 5 | 51.6259 ms |
| 6r5, record engine | 3a40ca4c | legacy single-fabric, 900 GB/s | **32.3196 ms** | 64.9668 ms | 16 of 46 | 1 | -- |
| base | 94b1aa30 | topology spec `specs/h100_rack_8node.json` | **62.4715 ms** | 63.2259 ms | 36 of 42 | 1 | 72.1501 ms |
| base, forced legacy | 94b1aa30 | legacy single-fabric, 900 GB/s | 31.2298 ms | 63.2259 ms | 16 of 42 | 1 | 64.3781 ms |


## The scope, as ruled

**PI RULING, dated 2026-11-29: (a) is RE-SCOPED to "the target's rank does not reproduce,
quantified and attributed". The model is NOT to be fixed.** The ruling is carried in the
record itself: `metrics.json.acceptance_scope` (written by `--derive`, which rewrites
metrics.json from the committed summary.json without measuring anything), and
`tests/test_3v6d4_model_history.py` fails if the record's numbers stop matching
`model_history.json`.

Three things follow from the ruling and are honoured below and in the record:

1. **The rankings are NOT comparable across the model change.** The 5o4.5 tree cannot be
   priced through the topology path at all (no spec file), so its ranking and this record's
   ranking are produced by different mechanisms. Only the DIFFERENCE between them is
   measurable, and that is what is attributed -- not "the fabric disagrees with the model".
2. **No claim is made about which convention is correct.** Neither the 6r5 DP payload choice
   nor the 450 GB/s one-directional rate is adjudicated here. The record quantifies and
   attributes the change; it does not decide it.
3. **The "2-way tie" claim is WITHDRAWN.** It was mine and it was wrong: at fa2d4113 the
   f=0.25 minimum is shared by **five** configs exactly (51.6259 ms), not two. The withdrawal
   is recorded in `metrics.json.acceptance_scope.withdrawn`, not only in this file.

`a_met` stays **false**: a re-scope says what (a) is about, not that it passed.

## What the numbers say

1. **"Same BASE" was the wrong premise, and it was mine.** The 5o4.5 tree cannot be priced
   through the topology path at all: `specs/h100_rack_8node.json` does not exist there, so
   its model ran on the legacy single-fabric path at 900 GB/s. The base prices through the
   spec. Two different mechanisms, so the 15.46x between them is not a fabric finding.

2. **The factor decomposes, and the script computes the split:**

       model code, same 900 GB/s rate:   4.0417 -> 31.2298 ms   7.73x
       rate convention (spec path):     31.2298 -> 62.4715 ms   2.00x
       total:                                                    15.46x
       target compute:                  51.6259 -> 63.2259 ms   +22.5%

   The single largest code step is the DP payload convention: `3a40ca4c` (gpu-sim-6r5,
   "payload convention fix: full P for all DP collectives") takes the target from 4.0417 to
   **32.3196 ms** -- the measured row, which is the 32.32 the commit message quotes -- and
   `83b95617` (a5ro) brings it to 31.2298. The 2.00x is the rate convention:
   `cd4fee4b` (gpu-sim-3v6d.1, "one effective rate for one link (450 GB/s)") wired into the
   ranking path by `8a17f45d` (gpu-sim-3v6d.5). So "the dp pricing changed" is true but not
   one commit: a payload-convention change (6r5) and a rate-convention change (3v6d.1/3v6d.5).

3. **THE TWO ENGINES DISAGREE, AND THAT IS THE REVIEWER'S ITEM 1.**
   `experiments/gpu-sim-5o4.5/metrics.json` records `"tied": 2` at f=0.25. That is CORRECT for
   the engine that produced it: asked through its own entry point
   (`sensitivity.winner_at_f`) at fa2d4113, the tree prices the target's comm at **8.0824 ms**
   and finds **2** ties, which `model_history.json` reproduces row for row. The record engine
   prices the same config at **4.0417 ms** and counts **5**, because comm at half that price
   fits under the f=0.25 overlap for three more configs. So the earlier draft's "five" was not a
   correction of the artifact -- it was a different engine's count -- and the withdrawal I wrote
   on top of it was the error. Both are corrected: the artifact stands, and the record says tie
   counts are not comparable across engines.

4. **(a) is not met, and the record says so.** At the base the target is rank 36 of 42 and
   its model step at f=0.25 is 109.9 ms against a 72.15 ms winner; the simulated winner is a
   different config. What the model's change DID move is the target's rank at f: 1 of 46 at
   5o4.5, 36 of 42 now -- i.e. the target used to be *tie-first* (5 exact ties at 51.6259 ms,
   all compute-dominated so the overlap absorbed every comm term exactly) and is now clearly
   out of contention. The 2-way tie I described in the previous comment was wrong: at
   fa2d4113 the minimum is shared by FIVE configs, exactly, not two.

4. **What this does and does not establish.** It establishes that the bead's headline
   "the target does not reproduce" is a MODEL CHANGE (payload convention + rate convention +
   compute +22.5%), not a fabric measurement, and it quantifies each part. It does not
   establish that the model is wrong or right -- only that (a) as written cannot be satisfied
   by measuring the fabric, because the model the target was ranked under no longer exists.
   Re-scoping (a) to that finding is a PI decision, requested, not assumed.

## Reproduce

    python3 experiments/gpu-sim-3v6d.4/derive_model_history.py

writes `model_history.json` (deterministic: sorted keys, no timestamps, no host paths). Each
commit is priced twice where the spec exists -- the tree's own path, and the legacy 900 GB/s
path -- which is what separates the code change from the rate change.
