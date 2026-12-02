# The 4 MiB+ trace rows: why they are still not collected, measured

`experiments/gpu-sim-pkb/phase_payload_table.md` records `1048576 floats` (4 MiB) as
"segfault (not collected)". Two earlier explanations are now both dead: the 1 MiB payload cap
(reviewer, 2026-11-09 20:48) was retracted an hour later, and the "plugin silently fails to
load because `run_measure.sh` hardcodes a worktree path" was the real cause of the EMPTY trace
but not of a crash.

## What is fixed here

`run_measure.sh` resolved the net plugin from
`/home/gabe/Documents/gpu-sim/.lab/wt/gpu-sim-eut/...` -- a worktree that no longer exists. NCCL
then failed to load the plugin SILENTLY, wrote a header-only trace, and the empty trace was
recorded as "not collected". The script now resolves the plugin from its own directory
(`$M8/build/libncclNetSimFab.so`) and **exits 3 with a message rather than run with no plugin**:
an empty trace is not a measurement. The topology generator in the same script had the same
disease (a `sys.path.insert` naming the dead `gpu-sim-eut` worktree) and now resolves
`epic_cluster` relative to the script.

## What happens at 4 MiB once the plugin really loads (measured)

    bash experiments/gpu-sim-m3d.8/build.sh
    bash experiments/gpu-sim-pkb/run_measure.sh uniform fake on 4194304 test43hn /tmp/t.trace

Trace: 143 lines, both ranks reach the collective, and then, on BOTH ranks:

    size=4194304 run=test43hn exit0=124 exit1=124
    plugin: transfer failed: EINVAL reason=unknown
    NO isend in trace

`exit0=124 exit1=124` is `timeout`, and the plugin reports `EINVAL` from
`fg_fab_transfer()`. The contract site is `src/fakegpu_fabric.c`:

```c
static int fg_send_common(...) {
    if (!f || !buf || peer < 0 || peer >= f->nranks || n > FG_FAB_MAX_PAYLOAD) {
        return FG_FAB_EINVAL;   /* gpu-sim-z3a: n == 0 is a legal message, not an error */
    }
```

with `FG_FAB_MAX_PAYLOAD` a hard 1 MiB (`include/fakegpu_fabric.h`). THAT WAS MY INFERENCE, AND IT
IS WRONG: the same file's `fg_fab_transfer_ex()` has an earlier guard,
`if (link_id >= (int)nlinks) return FG_FAB_EINVAL`, and the plugin had never installed a link
table (`fg_fab_links_init` was only called from `fakegpu_nccl.c`). Every per-link transfer was
refused for that reason, at every size. The payload cap was never reached: `v12_isend` returns
`ncclInvalidArgument` for `size > CAP` and never calls the fabric at all.

## CORRECTED 2026-11-29: the cause was NOT a payload cap

The PI ruled the chunking contract a separate bead (filed as **gpu-sim-hqxw**), and that bead
then measured the premise and refuted it. The EINVAL above is not a cap: the net plugin never
called `fg_fab_links_init()`, so the fabric's link table was empty and `fg_fab_transfer_ex()`
rejected EVERY per-link transfer with EINVAL -- at 1 MiB and 2 MiB exactly as at 4 MiB and 8 MiB.
A run with no topology never enters that branch, which is why "2 MiB worked, 4 MiB did not" looked
like a size effect. gpu-sim-hqxw carries the fix (one call in `v12_init`, 16 isends per rank,
chunk = S/16, 3 digests, delay = chunk/(bw*125)+latency exactly) -- but that branch is UNLANDED at
this tip: `git ls-tree -r HEAD -- experiments/gpu-sim-hqxw` is empty, so the rows are NOT collected
here and there is no rows.json in this tree to cite. metrics.json's `four_mib_rows` says the same
thing in one line ("NOT COLLECTED, and NOT because of a payload cap: the link table was empty, so
every per-link transfer was refused with EINVAL at 1/2/4/8 MiB"). When hqxw lands, this paragraph
gets a resolvable cite and the rows can
be collected; until then the citation is explicitly a declaration, not a measurement.

Everything below is kept because the measurement itself (both ranks reach the collective, 143-line
trace, no isend, exit 124) is right; only the CAUSE in it is wrong.

## Why it is not fixed here

The fix is a chunking contract at the transport boundary: `v12_isend`/`v12_irecv` must split a
request into pieces <= `FG_FAB_MAX_PAYLOAD` and match them one-for-one, with the wire delay
accounted per chunk (`delay_us` above sums the whole payload today). That changes message
identity and matching for EVERY size in a plugin that four landed experiments consume
(m3d.8, pkb, eut, 3v6d.3). It is a bead of its own, not a side effect of a contention-regime
task, and doing it badly would silently change numbers that already landed.

Until then the honest statement about 4 MiB+ is: **refused at the transport boundary with
EINVAL because the fabric's link table was empty -- at 1/2/4/8 MiB alike, not at a payload cap --
measured, traced, and not collected.** That is the whole cause: an earlier
version of this record also blamed an "enforced vs predicted delta 52.9%", which does not reproduce
at this tip (0.0005% at 2^20x2, 0.0011% at 2^20x8) and is withdrawn in phase_payload_table.md. The
payload cap is a separate contract (gpu-sim-hqxw, unlanded). The 2 MiB row in the payload table
still reproduces (chunk 131072 bytes), which is as far as this table measures.
